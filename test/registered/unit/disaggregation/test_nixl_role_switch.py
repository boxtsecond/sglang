"""NIXL peer lifetime across runtime PD role switching.

A decode process rebuilt by a role switch registers a new NIXL agent (fresh
UUID) for the same process and rank. A fixed prefill must order those
registrations by role generation, retire the superseded agent once nothing can
still write through its dlists, and reject a late registration from an older
incarnation instead of accumulating one peer per D-P-D cycle.
"""

import asyncio
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from sglang.srt.disaggregation.common.conn import CommonKVBootstrapServer
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl.conn import KVArgsRegisterInfo, NixlKVManager
from sglang.srt.disaggregation.nixl.transport import NixlTransport
from sglang.srt.disaggregation.transport.base import Status
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOM = 11


def _registration(
    agent_name: str, *, process_id=None, generation=None, rank=0
) -> KVArgsRegisterInfo:
    return KVArgsRegisterInfo(
        room="None",
        endpoint="10.0.0.3",
        dst_port=6000,
        agent_name=agent_name,
        agent_metadata=b"metadata",
        dst_kv_ptrs=[0x2000],
        dst_kv_mem_kinds=["VRAM"],
        dst_aux_ptrs=[0x3000],
        dst_state_data_ptrs=[],
        gpu_id=0,
        decode_tp_size=1,
        decode_tp_rank=rank,
        dst_kv_item_len=16,
        dst_kv_item_lens=[16],
        pd_process_id=process_id,
        pd_role_generation=generation,
    )


def _prefill_manager() -> NixlKVManager:
    mgr = object.__new__(NixlKVManager)
    mgr.disaggregation_mode = DisaggregationMode.PREFILL
    mgr._peer_registry_lock = threading.Lock()
    mgr._peer_writes = {}
    mgr._stale_peers = set()
    mgr._peer_generations = {}
    mgr._peer_reload_times = {}
    mgr.decode_kv_args_table = {}
    mgr._peers = {}
    mgr._prepared_state_plans = {}
    mgr._state_layout_rejections = {}
    mgr._slice_dst = {}
    mgr.transfer_infos = {}
    mgr._staging_outstanding = {}
    mgr.transport = NixlTransport(agent=MagicMock())
    mgr.requires_dcp_relayout = MagicMock(return_value=False)
    mgr._init_dcp_pack_buffers_once = MagicMock()
    mgr._validate_unified_peer = MagicMock()
    mgr.check_peer_aux_buffer_count = MagicMock()
    mgr._prepare_payload_xfer = MagicMock()
    mgr._prepare_state_xfer = MagicMock()
    return mgr


class TestPrefillPeerLifetime(CustomTestCase):
    def test_new_role_generation_retires_the_superseded_agent(self):
        mgr = _prefill_manager()
        mgr._add_remote_peer(_registration("old", process_id="proc", generation=1))
        mgr._add_remote_peer(_registration("other", process_id="other", generation=1))

        mgr.transport._layouts[""] = {"state:old": object(), "state:other": object()}
        mgr.transport._layouts["old"] = {"kv": object()}
        mgr._add_remote_peer(_registration("new", process_id="proc", generation=2))

        self.assertNotIn("old", mgr.decode_kv_args_table)
        self.assertNotIn("old", mgr._peers)
        self.assertIn("new", mgr.decode_kv_args_table)
        # An unrelated process keeps its peer.
        self.assertIn("other", mgr.decode_kv_args_table)
        mgr.transport._agent.remove_remote_agent.assert_called_once_with("old")

        self.assertNotIn("old", mgr.transport._layouts)
        self.assertNotIn("old", mgr.transport._remotes)
        self.assertEqual(set(mgr.transport._layouts[""]), {"state:other"})

    def test_active_room_defers_retirement_until_it_concludes(self):
        mgr = _prefill_manager()
        mgr._add_remote_peer(_registration("old", process_id="proc", generation=1))
        mgr.transfer_infos[ROOM] = {"old": SimpleNamespace(room=ROOM)}

        mgr._add_remote_peer(_registration("new", process_id="proc", generation=2))

        # The old dlists may still be written through this room.
        self.assertIn("old", mgr.decode_kv_args_table)
        self.assertIn("old", mgr._stale_peers)
        mgr.transport._agent.remove_remote_agent.assert_not_called()

        mgr.transfer_infos.clear()
        mgr._reap_stale_peers()

        self.assertNotIn("old", mgr.decode_kv_args_table)
        self.assertNotIn("old", mgr._peers)
        mgr.transport._agent.remove_remote_agent.assert_called_once_with("old")

    def test_claimed_peer_write_defers_retirement(self):
        mgr = _prefill_manager()
        mgr._add_remote_peer(_registration("old", process_id="proc", generation=1))
        mgr._peer_writes["old"] = 1

        mgr._add_remote_peer(_registration("new", process_id="proc", generation=2))
        self.assertIn("old", mgr.decode_kv_args_table)

        mgr._release_peer_writes(("old",))
        mgr._reap_stale_peers()
        self.assertNotIn("old", mgr.decode_kv_args_table)

    def test_unproven_writes_block_retirement(self):
        mgr = _prefill_manager()
        mgr._add_remote_peer(_registration("old", process_id="proc", generation=1))
        old = mgr._peers["old"].remote
        mgr.transport._agent.transfer.side_effect = RuntimeError("NIXL_ERR_BACKEND")
        handle = mgr.transport._post("xfer", old)
        self.assertIs(handle.result.status, Status.FAILED)

        mgr._add_remote_peer(_registration("new", process_id="proc", generation=2))
        mgr._reap_stale_peers()

        self.assertIn("old", mgr.decode_kv_args_table)
        self.assertIn("old", mgr._stale_peers)
        self.assertEqual(old.pending_writes, {handle})
        mgr.transport._agent.remove_remote_agent.assert_not_called()

        mgr._add_remote_peer(
            _registration("other-old", process_id="other", generation=1)
        )
        mgr._add_remote_peer(
            _registration("other-new", process_id="other", generation=2)
        )
        self.assertNotIn("other-old", mgr._peers)
        self.assertIn("old", mgr._peers)

    def test_late_registration_from_an_older_generation_is_rejected(self):
        mgr = _prefill_manager()
        mgr._add_remote_peer(_registration("current", process_id="proc", generation=3))

        mgr._add_remote_peer(_registration("late", process_id="proc", generation=2))

        self.assertNotIn("late", mgr.decode_kv_args_table)
        self.assertIn("current", mgr.decode_kv_args_table)
        mgr.transport._agent.remove_remote_agent.assert_not_called()

    def test_peer_generations_are_independent_across_ranks(self):
        mgr = _prefill_manager()
        mgr._add_remote_peer(
            _registration("rank0", process_id="proc", generation=1, rank=0)
        )

        mgr._add_remote_peer(
            _registration("rank1", process_id="proc", generation=2, rank=1)
        )

        self.assertEqual(set(mgr.decode_kv_args_table), {"rank0", "rank1"})

    def test_same_generation_naming_two_agents_is_rejected(self):
        mgr = _prefill_manager()
        mgr._add_remote_peer(_registration("first", process_id="proc", generation=1))

        mgr._add_remote_peer(_registration("second", process_id="proc", generation=1))

        self.assertNotIn("second", mgr.decode_kv_args_table)
        self.assertIn("first", mgr.decode_kv_args_table)

    def test_legacy_registration_without_identity_keeps_its_behavior(self):
        mgr = _prefill_manager()
        mgr._add_remote_peer(_registration("legacy"))
        mgr._add_remote_peer(_registration("legacy"))

        self.assertEqual(list(mgr.decode_kv_args_table), ["legacy"])
        self.assertIn("legacy", mgr._peers)
        mgr.transport._agent.remove_remote_agent.assert_not_called()


def _server() -> CommonKVBootstrapServer:
    with patch.object(CommonKVBootstrapServer, "run"):
        return CommonKVBootstrapServer("127.0.0.1", 0)


def _route_put(server, **fields):
    row = {
        "attn_tp_size": 1,
        "attn_tp_rank": 0,
        "attn_cp_size": 1,
        "attn_cp_rank": 0,
        "attn_dp_size": 1,
        "attn_dp_rank": 0,
        "pp_size": 1,
        "pp_rank": 0,
        "system_dp_size": 1,
        "system_dp_rank": 0,
        "rank_ip": "10.0.0.1",
        "rank_port": 6000,
        "page_size": 16,
        "kv_cache_dtype": "auto",
        "transfer_backend": "nixl",
    }
    row.update(fields)
    request = SimpleNamespace(json=AsyncMock(return_value=row))
    response = asyncio.run(server._handle_route_put(request))
    assert response.status == 200, response.text


def _route_get(server, **query):
    params = dict.fromkeys(
        ("prefill_dp_rank", "prefill_cp_rank", "target_tp_rank", "target_pp_rank"),
        "-1",
    )
    params.update(query)
    response = asyncio.run(server._handle_route_get(SimpleNamespace(query=params)))
    return response.status, json.loads(response.text)


class TestPrefillRouteIncarnation(CustomTestCase):
    def test_rank_route_replaces_incarnation_at_the_same_port(self):
        server = _server()
        query = {
            key: "0"
            for key in (
                "prefill_dp_rank",
                "prefill_cp_rank",
                "target_tp_rank",
                "target_pp_rank",
            )
        }
        for generation in (None, "first", "second"):
            _route_put(server, **({"pd_incarnation": generation} if generation else {}))
            status, rank = _route_get(server, **query)
            self.assertEqual(status, 200)
            if generation is None:
                self.assertNotIn("pd_incarnation", rank)
            else:
                self.assertEqual(rank["pd_incarnation"], generation)


if __name__ == "__main__":
    unittest.main()

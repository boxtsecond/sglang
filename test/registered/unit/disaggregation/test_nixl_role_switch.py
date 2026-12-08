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
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import zmq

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
    mgr._socket_cache = {}
    mgr._monitor_cache = {}
    mgr._socket_send_locks = {}
    mgr._socket_lock = threading.Lock()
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

    def test_rebuilt_prefill_imports_registered_decode_on_first_use(self):
        mgr = _prefill_manager()
        mgr.persistent_rank_endpoint = True
        mgr.local_ip = "127.0.0.1"
        port, listener = mgr._bind_rank_endpoint()
        self.addCleanup(listener.close, linger=0)
        endpoint = mgr.prefill_endpoint
        mgr._peer_generations = endpoint.generations

        def frames(name, generation):
            args = _registration(name, process_id="proc", generation=generation)
            # The oldest supported registration with the optional identity trailer.
            msg = [
                b"None",
                args.endpoint.encode(),
                b"6000",
                name.encode(),
                b"metadata",
                (0x2000).to_bytes(8, "little"),
                (0x3000).to_bytes(8, "little"),
                b"",
                b"",
                b"0",
                b"1",
                b"0",
                b"16",
            ]
            if generation is not None:
                msg.extend(
                    [b""] * 5
                    + [b"VRAM"]
                    + [b""] * 8
                    + [f"PD_ID:proc:{generation}".encode()]
                )
            return msg

        mgr._register_peer_frames(frames("fixed", None))
        mgr._register_peer_frames(frames("old", 1))
        mgr._register_peer_frames(frames("current", 2))
        self.assertEqual(set(endpoint.registrations), {"current", "fixed"})
        rebuilt = _prefill_manager()
        rebuilt.persistent_rank_endpoint = True
        rebuilt.prefill_endpoint = endpoint
        rebuilt._peer_generations = endpoint.generations
        self.assertEqual(rebuilt._bind_rank_endpoint(), (port, listener))
        self.assertFalse(rebuilt._peers)
        rebuilt._register_peer_frames(frames("old", 1))
        self.assertFalse(rebuilt._restore_peer("old"))
        self.assertTrue(rebuilt._restore_peer("current"))
        self.assertIn("current", rebuilt._peers)
        self.assertIsNot(rebuilt._peers["current"], mgr._peers["current"])
        self.assertTrue(rebuilt._restore_peer("current"))
        rebuilt.transport._agent.add_remote_agent.assert_called_once()
        self.assertTrue(rebuilt._restore_peer("fixed"))
        self.assertIn("fixed", rebuilt._peers)

        # A decode can rebuild too, before the new prefill imports its predecessor.
        another = _prefill_manager()
        another.prefill_endpoint = endpoint
        another._peer_generations = endpoint.generations
        another._register_peer_frames(frames("latest", 3))
        another._register_peer_frames(frames("current", 2))
        another._register_peer_frames(frames("latest", 3))
        self.assertFalse(another._restore_peer("current"))
        self.assertEqual(set(endpoint.registrations), {"fixed", "latest"})
        self.assertEqual(set(another._peers), {"latest"})
        self.assertFalse(another._stale_peers)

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


class TestPrefillControlSockets(CustomTestCase):
    def setUp(self):
        self.mgr = _prefill_manager()
        self.mgr.defer_decode_allocation = False
        self.mgr._zmq_ctx = zmq.Context()
        self.addCleanup(self.mgr._zmq_ctx.destroy, linger=0)

    def _register(self, owner, generation, listener=None):
        if listener is None:
            listener = self.mgr._zmq_ctx.socket(zmq.PULL)
            listener.bind_to_random_port("tcp://127.0.0.1")
            listener.rcvtimeo = 3000
            self.addCleanup(listener.close, linger=0)
        endpoint = listener.getsockopt_string(zmq.LAST_ENDPOINT)
        agent = f"{owner}-{generation}"
        peer = _registration(agent, process_id=owner, generation=generation)
        peer.endpoint, peer.dst_port = "127.0.0.1", int(endpoint.rsplit(":", 1)[1])
        self.mgr._add_remote_peer(peer)
        frames = [agent.encode()]
        self.mgr._send_multipart_locked(endpoint, frames)
        self.assertEqual(listener.recv_multipart(), frames)
        return listener, endpoint

    def test_generation_changes_bound_socket_and_monitor_counts(self):
        mgr = self.mgr
        previous = ()
        for generation in range(8):
            _, endpoint = self._register("decode", generation)
            for cache in (
                mgr._socket_cache,
                mgr._monitor_cache,
                mgr._socket_send_locks,
            ):
                self.assertEqual(set(cache), {endpoint})
            self.assertTrue(all(sock.closed for sock in previous))
            previous = (mgr._socket_cache[endpoint], mgr._monitor_cache[endpoint])
            self.assertFalse(any(sock.closed for sock in previous))

    def test_shared_endpoint_survives_until_the_last_reference_drains(self):
        mgr = self.mgr
        listener, shared = self._register("a", 1)
        sockets = (mgr._socket_cache[shared], mgr._monitor_cache[shared])
        self._register("a", 2, listener)
        self._register("b", 1, listener)
        moved, _ = self._register("a", 3)
        self.assertIs(mgr._socket_cache[shared], sockets[0])
        mgr.transfer_infos[ROOM] = {"b-1": SimpleNamespace(room=ROOM)}
        self._register("b", 2, moved)
        self.assertFalse(any(sock.closed for sock in sockets))
        mgr._send_multipart_locked(shared, [b"draining"])
        self.assertEqual(listener.recv_multipart(), [b"draining"])
        mgr.transfer_infos.clear()
        mgr._reap_stale_peers()
        self.assertTrue(all(sock.closed for sock in sockets))

    def test_retirement_waits_for_in_flight_send(self):
        mgr = self.mgr
        listener, endpoint = self._register("decode", 1)
        old_socket = mgr._socket_cache[endpoint]
        sending, finish, retiring = (threading.Event() for _ in range(3))
        connect = mgr._connect
        retire = mgr._retire_sender_endpoint

        def pause_send(address, **kwargs):
            sock = connect(address, **kwargs)
            if sock is old_socket:
                sending.set()
                self.assertTrue(finish.wait(3))
            return sock

        def observe_retirement(address, cleanup):
            retire(address, cleanup)
            cleanup.callback(retiring.set)

        with (
            ThreadPoolExecutor(2) as pool,
            patch.object(mgr, "_connect", pause_send),
            patch.object(mgr, "_retire_sender_endpoint", observe_retirement),
        ):
            sender = pool.submit(mgr._send_multipart_locked, endpoint, [b"in-flight"])
            try:
                self.assertTrue(sending.wait(3))
                replacement = pool.submit(self._register, "decode", 2)
                self.assertTrue(retiring.wait(3))
                self.assertFalse(old_socket.closed)
                self._register("other", 1, listener)
            finally:
                finish.set()
            sender.result(timeout=3)
            replacement.result(timeout=3)
        self.assertTrue(old_socket.closed)
        self.assertFalse(mgr._socket_cache[endpoint].closed)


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
            fields = (
                {"pd_incarnation": generation, "persistent_rank_endpoint": True}
                if generation
                else {}
            )
            _route_put(server, **fields)
            status, rank = _route_get(server, **query)
            self.assertEqual(status, 200)
            if generation is None:
                self.assertNotIn("pd_incarnation", rank)
                self.assertNotIn("persistent_rank_endpoint", rank)
            else:
                self.assertEqual(rank["pd_incarnation"], generation)
                self.assertTrue(rank["persistent_rank_endpoint"])


if __name__ == "__main__":
    unittest.main()

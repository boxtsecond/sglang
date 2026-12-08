"""Deferred decode-side KV release on the NIXL backend.

NIXL posts transfers asynchronously and the worker polls their handles. The
bootstrap thread records the ACK target while a transfer is outstanding; only
the worker can send that ACK after every handle reaches DONE.
"""

import queue
import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from test_deferred_decode_kv_release import (
    ABORT_GENERATION,
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
)

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.messages import AckTarget
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl import conn as nixl_conn
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nixl_utils import attach_nixl_transport
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")

ROOM = 11
SECOND_ROOM = ROOM + 1
DECODE_IP = "10.0.0.3"
DECODE_PORT = 6000


def _manager(
    *, enabled: bool = True, status: KVPoll | None = KVPoll.WaitingForInput
) -> NixlKVManager:
    manager = NixlKVManager.__new__(NixlKVManager)
    manager.customized_info_enabled = False
    manager.exchange_aux_item_lens = False
    manager.enable_kv_packing = False
    manager.enable_deferred_decode_kv_release = enabled
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._staging_outstanding = {}
    manager._peer_registry_lock = threading.Lock()
    manager._peer_writes = {}
    manager._stale_peers = set()
    manager._peer_generations = {}
    manager._peer_reload_times = {}
    manager.transfer_infos = {}
    manager.request_status = {} if status is None else {ROOM: status}
    manager._sent = []
    manager._send_abort_ack = lambda *args: manager._sent.append(args)
    manager.record_failure = MagicMock()
    manager.update_status = MagicMock(
        side_effect=lambda room, value: manager.request_status.__setitem__(room, value)
    )
    manager.check_status = lambda room: manager.request_status[room]
    return manager


def _chunk(room: int = ROOM) -> TransferKVChunk:
    return TransferKVChunk(
        room=room,
        prefill_kv_indices=np.array([1], dtype=np.int32),
        index_slice=slice(0, 1),
        is_last_chunk=False,
        prefill_aux_index=None,
        state_indices=None,
    )


class TestNixlAbortNotification(
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
    CustomTestCase,
):
    room = ROOM
    decode_ip = DECODE_IP
    decode_port = DECODE_PORT

    def _make_abort_manager(self, status: KVPoll | None):
        return _manager(status=status)

    def _provoke_worker_failure(self, manager) -> None:
        manager.enable_staging = False
        manager._staging_ctx = None
        manager._staging_outstanding = defaultdict(int)
        manager.transfer_infos = {ROOM: {}}
        manager.exceptions = {}
        # A handle that never settles may still be writing, so the chunk stays
        # counted and the room is poisoned instead of notified.
        manager.conclude_failure = MagicMock()
        manager._await_handles = MagicMock(return_value=(False, True))
        manager.check_status = MagicMock(side_effect=RuntimeError("worker error"))
        queue = SimpleNamespace(
            get=MagicMock(side_effect=(_chunk(), KeyboardInterrupt()))
        )

        with patch("sglang.srt.disaggregation.nixl.conn.logger.exception"):
            with self.assertRaises(KeyboardInterrupt):
                manager.transfer_worker(queue)
        manager.check_status = lambda room: manager.request_status[room]

    def test_worker_skip_between_failure_and_target_registration_still_acks(self):
        manager = _manager()
        manager._staging_outstanding[ROOM] = 1
        update_status = manager.update_status.side_effect

        def fail_then_skip(room, status):
            update_status(room, status)
            # Window 1: the worker skips after Failed but before target
            # registration, so the bootstrap thread must observe zero and ACK.
            manager._staging_outstanding.pop(room, None)
            manager._maybe_ack_drained_abort(room)

        manager.update_status = MagicMock(side_effect=fail_then_skip)

        claimed = manager._handle_abort_notification(self._abort_message())

        self.assertTrue(claimed)
        self.assertEqual(
            manager._sent,
            [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))],
        )
        self.assertEqual(manager._deferred_ack_targets, {})

    def test_settled_worker_failure_uncounts_chunk_and_acks(self):
        # Every handle settled, so the writes are over: decode is told via
        # conclude_failure, and its ABORT, which lands while the chunk is
        # still counted, must be ACKed once the worker uncounts the chunk.
        manager = _manager()
        manager.enable_staging = False
        manager._staging_ctx = None
        manager._staging_outstanding = defaultdict(int)
        manager.transfer_infos = {ROOM: {}}
        manager.exceptions = {}
        manager.check_status = MagicMock(side_effect=RuntimeError("worker error"))

        def notify_decode(**kwargs):
            manager.check_status = lambda room: manager.request_status[room]
            self._dispatch_abort(manager)

        manager.conclude_failure = MagicMock(side_effect=notify_decode)
        queue = SimpleNamespace(
            get=MagicMock(side_effect=(_chunk(), KeyboardInterrupt()))
        )

        with patch("sglang.srt.disaggregation.nixl.conn.logger.exception"):
            with self.assertRaises(KeyboardInterrupt):
                manager.transfer_worker(queue)

        manager.conclude_failure.assert_called_once()
        self.assertEqual(manager._staging_outstanding[ROOM], 0)
        self.assertNotIn(ROOM, manager._deferred_ack_poisoned_rooms)
        self.assertEqual(
            manager._sent,
            [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))],
        )
        self.assertEqual(manager._deferred_ack_targets, {})

    def test_role_switch_teardown_refuses_a_transfer_the_worker_gave_up_on(self):
        manager = _manager()
        self._provoke_worker_failure(manager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        transfers = queue.Queue()
        worker = threading.Thread(target=transfers.get, daemon=True)
        manager.transfer_queues = [transfers]
        manager._worker_threads = [worker]
        worker.start()
        self.addCleanup(transfers.put, None)
        manager._stopped = False
        manager._kv_packers = []
        manager._cp_slice_pack_buffers = []
        manager._dcp_pack_buffers = None
        manager._zmq_ctx = MagicMock()
        manager.transport = transport = MagicMock()

        with self.assertRaisesRegex(RuntimeError, "cannot prove"):
            manager.teardown()
        self.assertTrue(manager._stopped)
        self.assertFalse(worker.is_alive())
        transport.close.assert_not_called()

    def test_rejected_post_marks_writes_unproven_without_deferred_release(self):
        """NIXL can put a rejected post on the wire in any ACK mode, so the
        manager must keep its agent even without deferred decode KV release."""
        manager = _manager(status=KVPoll.Transferring)
        self._prepare_worker(manager, num_peers=2)
        manager.enable_deferred_decode_kv_release = False
        posts = iter(("PROC", nixl_conn._NIXL_TRANSPORT_ERRORS[0]("NIXL_ERR_BACKEND")))

        def post(handle):
            result = next(posts)
            if isinstance(result, Exception):
                raise result
            return result

        self.agent.transfer.side_effect = post
        self.agent.check_xfer_state.return_value = "DONE"
        queue = SimpleNamespace(
            get=MagicMock(side_effect=(_chunk(), KeyboardInterrupt()))
        )

        with self.assertRaises(KeyboardInterrupt):
            manager.transfer_worker(queue)

        self.assertTrue(manager._unproven_writes)
        # Room reuse and bookkeeping must never clear it.
        manager._pop_staging_outstanding(ROOM)
        manager.transfer_infos.clear()
        manager.request_status.clear()
        manager._deferred_ack_poisoned_rooms.clear()
        self.assertTrue(manager._unproven_writes)

        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.transfer_queues = []
        manager._worker_threads = []
        manager._stopped = False
        manager._kv_packers = []
        manager._cp_slice_pack_buffers = []
        manager._dcp_pack_buffers = None
        manager._zmq_ctx = MagicMock()
        manager.transport = transport = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "cannot prove"):
            manager.teardown()
        transport.close.assert_not_called()
        manager._zmq_ctx.destroy.assert_not_called()

    def test_failed_second_prepare_preserves_first_post_across_room_reuse(self):
        manager = _manager(status=KVPoll.Transferring)
        self._prepare_worker(manager, num_peers=1)
        manager.pd_incarnation = "switchable-prefill"
        remote = manager._peers["decode-0"].remote
        remote.pending_writes = set()
        self.agent.make_prepped_xfer.side_effect = [object(), None]
        self.agent.transfer.return_value = "PROC"
        self.agent.check_xfer_state.return_value = "PROC"
        send_segment = manager.send_kvcache

        def send_two_segments(*args):
            first = send_segment(*args)
            return first + send_segment(*args)

        manager.send_kvcache = send_two_segments
        chunks = iter((_chunk(), _chunk(), None))
        with patch.object(nixl_conn, "NIXL_ERR_SETTLE_TIMEOUT_S", 0):
            manager.transfer_worker(SimpleNamespace(get=lambda: next(chunks)))
        manager.request_status.clear()
        manager.update_status(ROOM, KVPoll.WaitingForInput)
        self.assertTrue(manager._unproven_writes)
        self.assertEqual(len(remote.pending_writes), 1)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.transfer_queues = []
        manager._worker_threads = []
        with self.assertRaisesRegex(RuntimeError, "cannot prove"):
            manager.teardown()
        self.agent.deregister_memory.assert_not_called()

    def _prepare_worker(self, manager, num_peers: int) -> None:
        """Wire transfer_worker to MLA decode peers over the prepped path."""
        manager.enable_staging = False
        manager._staging_ctx = None
        manager._staging_outstanding = defaultdict(int)
        manager._prepared_state_plans = {}
        manager._state_layout_rejections = {}
        manager._slice_dst = {}
        manager.exceptions = {}
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.attn_tp_size = 1
        manager.transfer_source_rank = 0
        manager.src_mem_kind = "VRAM"
        manager._num_slots_src = 4
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[0x1000],
            kv_data_lens=[64],
            kv_item_lens=[16],
            aux_data_ptrs=[0x3000],
            aux_item_lens=[64],
        )
        agent_names = [f"decode-{i}" for i in range(num_peers)]
        self.agent = MagicMock()
        self.agent.make_prepped_xfer.side_effect = lambda *args: object()
        attach_nixl_transport(
            manager, self.agent, kv=[0x1000], peers=agent_names, peer_kv=[0x2000]
        )
        manager._init_equal_tp_prep_handle("", manager._local_keys.kv, num_slots=4)
        manager.decode_kv_args_table = {}
        manager.transfer_infos = {ROOM: {}}
        for agent_name in agent_names:
            manager._init_equal_tp_prep_handle(
                agent_name, manager._peers[agent_name].keys.kv, num_slots=4
            )
            manager.decode_kv_args_table[agent_name] = SimpleNamespace(
                endpoint=DECODE_IP,
                dst_port=DECODE_PORT,
                unified_layout_error=None,
                decode_tp_size=1,
                requires_dcp_relayout=False,
                kv_xfer_segments=None,
                dst_homogeneous_mem_kind="VRAM",
                dst_kv_ptrs=[0x2000],
                dst_aux_ptrs=[0x4000],
                dst_aux_item_lens=None,
                dst_num_slots=None,
                gpu_id=0,
            )
            manager.transfer_infos[ROOM][agent_name] = SimpleNamespace(
                room=ROOM,
                is_dummy=False,
                agent_name=agent_name,
                dst_kv_indices=np.array([1], dtype=np.int32),
            )
        manager.conclude_failure = MagicMock(
            side_effect=lambda **kw: manager.update_status(
                kw["bootstrap_room"], KVPoll.Failed
            )
        )
        manager._reload_invalidated_peers = MagicMock()

    def test_rejected_post_never_acks(self):
        """NIXL raises when it rejects a post and does not wait for writes it
        already put on the wire, so after the first decode peer's write is DONE
        and the second peer's post raises, neither an ABORT that arrived
        mid-transfer nor a later one may be ACKed."""
        manager = _manager(status=KVPoll.Transferring)
        self._prepare_worker(manager, num_peers=2)
        posts = iter(("PROC", nixl_conn._NIXL_TRANSPORT_ERRORS[0]("NIXL_ERR_BACKEND")))

        def post(handle):
            result = next(posts)
            if isinstance(result, Exception):
                self._dispatch_abort(manager)
                raise result
            return result

        self.agent.transfer.side_effect = post
        self.agent.check_xfer_state.return_value = "DONE"
        queue = SimpleNamespace(
            get=MagicMock(side_effect=(_chunk(), KeyboardInterrupt()))
        )

        with self.assertRaises(KeyboardInterrupt):
            manager.transfer_worker(queue)
        self._dispatch_abort(manager)

        self.assertEqual(self.agent.transfer.call_count, 2)
        manager.conclude_failure.assert_called_once()
        self.assertEqual(manager._staging_outstanding[ROOM], 0)
        self.assertEqual(manager._sent, [])

    def test_mixed_room_retires_only_the_peer_whose_write_reached_done(self):
        """An uncertain post or poll must not pin the other peer in the room."""
        for failure, unsafe in (("post", "decode-1"), ("poll", "decode-0")):
            with self.subTest(failure=failure):
                manager = _manager(enabled=False, status=KVPoll.Transferring)
                self._prepare_worker(manager, num_peers=2)
                for name, peer in manager._peers.items():
                    manager._peer_generations[(name, 0)] = (1, name)
                    peer.remote.pending_writes = set()

                # Give each NIXL transfer the name of its destination.
                self.agent.make_prepped_xfer.side_effect = ["decode-0", "decode-1"]
                if failure == "post":
                    self.agent.transfer.side_effect = [
                        "PROC",
                        nixl_conn._NIXL_TRANSPORT_ERRORS[0]("NIXL_ERR_BACKEND"),
                    ]
                    self.agent.check_xfer_state.return_value = "DONE"
                else:
                    self.agent.transfer.return_value = "PROC"
                    states = iter(["PROC", "DONE"])
                    self.agent.check_xfer_state.side_effect = lambda name: (
                        "ERR" if name == unsafe else next(states)
                    )
                queue = SimpleNamespace(get=MagicMock(side_effect=(_chunk(), None)))
                manager.transfer_worker(queue)

                self.assertEqual(self.agent.transfer.call_count, 2)
                self.assertTrue(manager._unproven_writes)
                self.assertFalse(manager._peer_writes)
                for name, peer in manager._peers.items():
                    self.assertEqual(
                        len(peer.remote.pending_writes), int(name == unsafe)
                    )

                manager.transfer_infos.clear()
                manager._stale_peers.update(manager._peers)
                manager._reap_stale_peers()
                self.assertEqual(set(manager._peers), {unsafe})

    def test_next_chunk_owns_only_its_own_failure_after_a_rejected_post(self):
        """A later room can fail before its first post on the same worker and peer."""
        manager = _manager(status=KVPoll.Transferring)
        self._prepare_worker(manager, num_peers=1)
        manager.pd_incarnation = "switchable-prefill"
        peer = manager._peers["decode-0"]
        peer.remote.pending_writes = set()
        manager.request_status[SECOND_ROOM] = KVPoll.WaitingForInput
        first = manager.transfer_infos[ROOM]["decode-0"]
        manager.transfer_infos[SECOND_ROOM] = {
            "decode-0": SimpleNamespace(
                room=SECOND_ROOM,
                is_dummy=False,
                agent_name="decode-0",
                dst_kv_indices=first.dst_kv_indices,
            )
        }
        # The first room's post is rejected; the second cannot create its transfer.
        self.agent.make_prepped_xfer.side_effect = [object(), None]
        self.agent.transfer.side_effect = nixl_conn._NIXL_TRANSPORT_ERRORS[0](
            "NIXL_ERR_BACKEND"
        )
        chunks = iter((_chunk(ROOM), _chunk(SECOND_ROOM), None))

        manager.transfer_worker(SimpleNamespace(get=lambda: next(chunks)))

        self.assertEqual(self.agent.transfer.call_count, 1)
        notified = [
            call.kwargs["bootstrap_room"]
            for call in manager.conclude_failure.call_args_list
        ]
        self.assertEqual(notified, [ROOM, SECOND_ROOM])
        self.assertEqual(manager.check_status(SECOND_ROOM), KVPoll.Failed)
        self.assertEqual(manager._staging_outstanding[SECOND_ROOM], 0)
        self.assertEqual(manager._staging_outstanding[ROOM], 0)
        # The rejected write stays unprovable, so the peer and its handle stay.
        self.assertTrue(manager._unproven_writes)
        self.assertIn("decode-0", manager._peers)
        self.assertEqual(len(peer.remote.pending_writes), 1)


if __name__ == "__main__":
    unittest.main()

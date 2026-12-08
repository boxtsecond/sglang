import asyncio
import concurrent.futures
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from sglang.srt import runtime_context as rc  # noqa: E402
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.disaggregation import role_switch  # noqa: E402
from sglang.srt.disaggregation.base.conn import KVArgs
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.common.utils import FastQueue  # noqa: E402
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.disaggregation.nixl import conn as nixl_conn  # noqa: E402
from sglang.srt.disaggregation.nixl.conn import NixlKVManager  # noqa: E402
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import disagg_service  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    BatchTokenizedGenerateReqInput,
    PdRoleSwitchReqInput,
    ShutdownReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nixl_utils import attach_nixl_transport  # noqa: E402
from sglang.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class TestHandlePdRoleSwitch(unittest.TestCase):
    """Cover the control-plane contract of Scheduler.handle_pd_role_switch.

    Only the role-flip *decision* logic is exercised here (no GPU): the heavy
    teardown/rebuild is mocked, so this asserts the guard branches and the
    orchestration order without standing up a model.
    """

    def setUp(self):
        rc.reset_context()

    def tearDown(self):
        rc.reset_context()

    def _scheduler(self, mode, *, enable=True, idle=True, resolve_pd=False, **config):
        s = Scheduler.__new__(Scheduler)
        sa = ServerArgs(
            model_path="dummy",
            disaggregation_mode=mode.value,
            enable_pd_role_switch=enable,
            **config,
        )
        if resolve_pd:
            handle_pd_disaggregation(sa)
        rc.get_context().set_server_args(sa)
        s.server_args = sa
        s.is_fully_idle = MagicMock(return_value=idle)
        s.request_lists = MagicMock(return_value={})
        teardown_patcher = patch.object(role_switch, "teardown_disaggregation")
        s.teardown_disaggregation = teardown_patcher.start()
        self.addCleanup(teardown_patcher.stop)
        s.init_disaggregation = MagicMock()
        s.gc_controller = MagicMock()
        s._event_loop_should_restart = False
        s._pd_role_switch_in_progress = False
        s._pd_role_switch_unhealthy = False
        s.tp_worker = MagicMock()
        return s

    def test_rejected_when_not_idle(self):
        s = self._scheduler(DisaggregationMode.PREFILL, idle=False)
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("not idle", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_while_a_retract_pause_holds_requests(self):
        s = self._scheduler(DisaggregationMode.DECODE)
        # is_fully_idle skips held requests, so it still reports idle.
        held = IndexedReqList(ListKind.PD_HELD)
        move([MagicMock(owner_list=None)], held)
        s.request_lists.return_value = {ListKind.PD_HELD: held}
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="prefill")
        )
        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_decode_graph_headroom_is_missing(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.tp_worker.get_decode_cuda_graph_bs.return_value = []
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )

        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("decode_cuda_graph_memory_gb is required", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_decode_graph_headroom_is_insufficient(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.device = "cuda"
        s.tp_worker.get_decode_cuda_graph_bs.return_value = []
        with patch.object(role_switch, "get_available_gpu_memory", return_value=0.5):
            out = Scheduler.handle_pd_role_switch(
                s,
                PdRoleSwitchReqInput(
                    new_role="decode",
                    decode_cuda_graph_memory_gb=1.0,
                ),
            )

        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("insufficient decode CUDA graph headroom", out.message)
        s.teardown_disaggregation.assert_not_called()
        self.assertEqual(rc.get_disagg().disaggregation_mode, "prefill")

    def test_rejected_when_switch_in_progress(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s._pd_role_switch_in_progress = True
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("in progress", out.message)
        self.assertFalse(out.terminal_failure)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_unhealthy(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s._pd_role_switch_unhealthy = True
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        self.assertTrue(out.terminal_failure)
        s.teardown_disaggregation.assert_not_called()

    def test_rebuild_failure_marks_unhealthy_and_notifies(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        # Rebuild of the new role fails after the old role was torn down.
        s.init_disaggregation = MagicMock(side_effect=RuntimeError("boom"))

        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )

        # Fail loud (notify), mark unhealthy, no in-place rollback attempt.
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        self.assertTrue(out.terminal_failure)
        self.assertIn("restart", out.message)
        self.assertTrue(s._pd_role_switch_unhealthy)
        self.assertFalse(s._event_loop_should_restart)
        self.assertFalse(s._pd_role_switch_in_progress)
        # Teardown + rebuild attempted exactly once (no rollback).
        self.assertEqual(s.teardown_disaggregation.call_count, 1)
        self.assertEqual(s.init_disaggregation.call_count, 1)
        # The override stands: every reader sees the new role.
        self.assertEqual(s.disaggregation_mode, DisaggregationMode.DECODE)
        # A subsequent switch is rejected because the instance is unhealthy.
        out2 = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="prefill")
        )
        self.assertFalse(out2.success)
        self.assertIn("unhealthy", out2.message)
        self.assertTrue(out2.terminal_failure)

    def test_failed_switch_exits_role_loop_and_rejects_pending_requests(self):
        for mode, rust in (
            (DisaggregationMode.PREFILL, False),
            (DisaggregationMode.DECODE, True),
        ):
            with self.subTest(mode=mode, rust=rust):
                s = self._scheduler(mode)
                s.init_disaggregation.side_effect = RuntimeError("registry unavailable")
                s.gracefully_exit = False
                s.rust_server = MagicMock() if rust else None
                s.session_controller = s.flush_wrapper = MagicMock()
                s.external_corpus_manager = None
                s.enable_unified_cache_external_linker = False
                s.scheduler_stage_metrics = None

                def control_only(req):
                    if not isinstance(req, PdRoleSwitchReqInput):
                        self.fail(
                            "dispatched inference after an unsuccessful role switch"
                        )
                    return s.handle_pd_role_switch(req)

                s._request_dispatcher = control_only
                s.send_control_output = MagicMock()
                s.ipc_channels = MagicMock()
                switch = PdRoleSwitchReqInput(
                    new_role="decode"
                    if mode == DisaggregationMode.PREFILL
                    else "prefill"
                )

                def request(rid):
                    return TokenizedGenerateReqInput(
                        rid=rid,
                        input_text="test",
                        input_ids=[1],
                        mm_inputs=None,
                        input_embeds=None,
                        token_type_ids=None,
                        sampling_params=None,
                        return_logprob=False,
                        logprob_start_len=0,
                        top_logprobs_num=0,
                        token_ids_logprob=None,
                        stream=False,
                    )

                pending = BatchTokenizedGenerateReqInput(
                    batch=[request("a"), request("b")]
                )
                s.request_receiver = MagicMock()
                s.request_receiver.recv_requests.side_effect = [
                    [request("c"), switch, ShutdownReq()]
                ]

                def dispatch(scheduler):
                    scheduler.process_input_requests([switch, pending])
                    self.fail("failed switch resumed the old role's transfer loop")

                role_switch.run_event_loop_supervisor(s, dispatch)

                self.assertTrue(s.gracefully_exit)
                outcomes = [
                    call.args[0] for call in s.send_control_output.call_args_list
                ]
                self.assertEqual(len(outcomes), 2)
                self.assertIn("registry unavailable", outcomes[0].message)
                self.assertIn("unhealthy", outcomes[1].message)
                aborts = (
                    s.rust_server._push_abort_frame
                    if rust
                    else s.ipc_channels.send_to_tokenizer.send_output
                )
                rejected = [call.args[0] for call in aborts.call_args_list]
                self.assertEqual([abort.rid for abort in rejected], ["a", "b", "c"])
                for abort in rejected:
                    self.assertEqual(abort.finished_reason["status_code"], 503)
                    self.assertIn("restart required", abort.finished_reason["message"])

    def test_teardown_failure_marks_unhealthy(self):
        """Teardown, the role flip and rebuild are one atomic step: a failure
        during teardown (not only rebuild) must also mark the instance unhealthy
        and must not proceed to rebuild."""
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.teardown_disaggregation.side_effect = RuntimeError("boom")

        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )

        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        self.assertTrue(out.terminal_failure)
        self.assertIn("restart", out.message)
        self.assertTrue(s._pd_role_switch_unhealthy)
        self.assertFalse(s._event_loop_should_restart)
        self.assertFalse(s._pd_role_switch_in_progress)
        # Teardown raised, so rebuild is never attempted.
        self.assertEqual(s.teardown_disaggregation.call_count, 1)
        s.init_disaggregation.assert_not_called()
        self.assertEqual(s.disaggregation_mode, DisaggregationMode.PREFILL)

    def test_bootstrap_registration_failure_during_rebuild(self):
        class Registry(BaseHTTPRequestHandler):
            def do_PUT(self):
                self.server.paths.append(self.path)
                self.send_response(self.server.statuses.pop(0))
                self.end_headers()

            def log_message(self, *_args):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Registry)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        for statuses in ([503] * 5, [503, 200]):
            with (
                self.subTest(statuses=statuses),
                envs.SGLANG_RUST_SERVER.override(False),
            ):
                httpd.statuses = list(statuses)
                httpd.paths = []
                s = self._scheduler(
                    DisaggregationMode.DECODE,
                    host="127.0.0.1",
                    disaggregation_bootstrap_port=httpd.server_port,
                    disaggregation_transfer_backend="nixl",
                )
                args = KVArgs()
                args.kv_cache_dtype_str = "auto"
                args.kv_item_lens = args.state_item_lens = args.state_types = []
                args.pp_rank = args.system_dp_rank = 0
                args.page_size = 16

                def rebuild():
                    args.require_bootstrap_registration = s._pd_role_switch_in_progress
                    manager = CommonKVManager(
                        args, DisaggregationMode.PREFILL, s.server_args
                    )
                    self.addCleanup(manager._zmq_ctx.destroy, linger=0)

                s.init_disaggregation.side_effect = rebuild
                with (
                    patch.dict("os.environ", SGLANG_HOST_IP="127.0.0.1"),
                    rc.get_parallel().override(
                        attn_tp_rank=0,
                        attn_cp_rank=0,
                        attn_dcp_rank=0,
                        attn_dp_rank=0,
                        pp_rank=0,
                        pp_group=None,
                    ),
                    patch("sglang.srt.disaggregation.common.conn.time.sleep"),
                ):
                    out = Scheduler.handle_pd_role_switch(
                        s, PdRoleSwitchReqInput(new_role="prefill")
                    )
                success = statuses[-1] == 200
                self.assertEqual(httpd.paths, ["/route"] * len(statuses), out.message)
                self.assertEqual(out.success, success, out.message)
                self.assertEqual(s._pd_role_switch_unhealthy, not success)
                self.assertEqual(s._event_loop_should_restart, success)
                if not success:
                    self.assertFalse(out.safe_to_restore)
                    self.assertIn("5 attempts: status 503", out.message)

    def test_bootstrap_port_follows_the_role_that_serves_it(self):
        for rust, registry, configured, prefill_port in (
            (True, True, {}, 30002),
            (True, True, {"disaggregation_bootstrap_port": 8996}, 30002),
            (True, False, {"disaggregation_bootstrap_port": 8996}, 8996),
            (False, True, {"disaggregation_bootstrap_port": 8996}, 8996),
        ):
            for start in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
                with (
                    self.subTest(
                        rust=rust, registry=registry, configured=configured, start=start
                    ),
                    envs.SGLANG_RUST_SERVER.override(rust),
                    patch.object(
                        disagg_service,
                        "rust_server_serves_kv_bootstrap",
                        return_value=registry,
                    ),
                ):
                    scheduler = self._scheduler(
                        start,
                        port=30002,
                        disaggregation_transfer_backend="nixl",
                        resolve_pd=True,
                        **configured,
                    )
                    ports = {
                        "decode": configured.get("disaggregation_bootstrap_port", 8998),
                        "prefill": prefill_port,
                    }
                    other = (
                        "decode" if start == DisaggregationMode.PREFILL else "prefill"
                    )
                    self.assertEqual(
                        rc.get_disagg().disaggregation_bootstrap_port,
                        ports[start.value],
                    )
                    for role in (other, start.value):
                        out = Scheduler.handle_pd_role_switch(
                            scheduler, PdRoleSwitchReqInput(new_role=role)
                        )
                        self.assertTrue(out.success, out.message)
                        self.assertEqual(
                            rc.get_disagg().disaggregation_bootstrap_port, ports[role]
                        )


class TestTerminalRoleSwitchFrontend(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_reply_fails_other_controls_even_without_a_switch_waiter(
        self,
    ):
        from fastapi import HTTPException

        from sglang.srt.entrypoints import http_server
        from sglang.srt.managers import tokenizer_control_mixin as control
        from sglang.srt.managers.io_struct import (
            FlushCacheReqInput,
            PdRoleSwitchReqOutput,
        )
        from sglang.srt.managers.tokenizer_manager import ServerStatus, TokenizerManager

        manager = object.__new__(TokenizerManager)
        manager.gracefully_exit = manager.is_pause = False
        manager.server_status = ServerStatus.Up
        manager.model_update_result = None
        manager.session_futures = {}
        manager._pause_continue_future = None
        manager.auto_create_handle_loop = lambda: None
        manager._dispatch_to_scheduler = lambda obj: None
        with patch.object(
            control, "get_parallel", return_value=SimpleNamespace(num_dp_ranks=2)
        ):
            manager.init_request_dispatcher()

        # A preflight rejection, including an overlapping call, is reversible.
        manager._result_dispatcher(
            PdRoleSwitchReqOutput(success=False, safe_to_restore=False)
        )
        self.assertTrue(manager.is_ready())
        flushed = asyncio.create_task(
            manager.flush_cache_communicator(FlushCacheReqInput())
        )
        await asyncio.sleep(0)
        # A single rank can fail after the HTTP caller has disconnected.
        disk_update = manager.model_update_result = (
            asyncio.get_running_loop().create_future()
        )
        session = manager.session_futures["session"] = (
            asyncio.get_running_loop().create_future()
        )
        manager._result_dispatcher(PdRoleSwitchReqOutput(terminal_failure=True))
        for future in (disk_update, session):
            with self.assertRaises(HTTPException) as error:
                await future
            self.assertEqual(error.exception.status_code, 503)
        with self.assertRaises(HTTPException) as rejected:
            await asyncio.wait_for(flushed, 1)
        self.assertEqual(rejected.exception.status_code, 503)
        with self.assertRaises(HTTPException):
            await manager.get_loads()
        manager.server_status = ServerStatus.Up
        self.assertFalse(manager.is_ready())
        with patch.object(
            http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager)
        ):
            self.assertEqual((await http_server.ready()).status_code, 503)
            for path in ("/health", "/health_generate"):
                request = SimpleNamespace(url=SimpleNamespace(path=path))
                self.assertEqual(
                    (await http_server.health_generate(request)).status_code, 503
                )


class TestPdRoleSwitchStartupValidation(unittest.TestCase):
    """--enable-pd-role-switch only rebuilds the small role-specific disagg
    structures on a flip; the per-role buffers of EP / MoE
    all-to-all / pipeline parallelism are sized at startup and not rebuilt, so
    a flip with those on would silently deadlock. The PD arg hook must reject
    the combination up-front instead of failing at flip time."""

    def setUp(self):
        super().setUp()
        # Rust-server mode does not serve /pd_role_switch, and its PD arg hook
        # imports the transfer backend (mori here, not installed in CI) to
        # check its bootstrap server, so pin the mode against an inherited
        # SGLANG_RUST_SERVER=1.
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))

    def _sa(self, **kw):
        base = dict(
            disaggregation_transfer_backend="mori",
            disaggregation_mode="prefill",
            disaggregation_decode_host_receive_threshold=1.0,
            enable_pd_role_switch=True,
            attn_dp_size=1,
            ep_join_mode=None,
            ep_size=1,
            moe_a2a_backend="none",
            pp_size=1,
            dp_size=1,
            dcp_size=1,
            speculative_algorithm=None,
        )
        base.update(kw)
        # Keep the production defaults for fields read by the shared PD hook.
        return ServerArgs(model_path="dummy", **base)

    def _run(self, sa):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        handle_pd_disaggregation(sa)

    def test_reject_dp_attention_local_control_broadcast(self):
        with self.assertRaisesRegex(ValueError, "local control broadcast"):
            self._run(
                self._sa(
                    tp_size=2,
                    attn_dp_size=2,
                    enable_dp_attention_local_control_broadcast=True,
                )
            )

    def test_reject_expert_parallelism(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(ep_size=8))
        self.assertIn("expert parallelism", str(ctx.exception))

    def test_reject_moe_a2a(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(moe_a2a_backend="mori"))
        self.assertIn("MoE all-to-all", str(ctx.exception))

    def test_reject_pipeline_parallelism(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(pp_size=2))
        self.assertIn("pipeline parallelism", str(ctx.exception))

    def test_reject_decode_context_parallelism(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(dcp_size=2))
        self.assertIn("decode context parallelism", str(ctx.exception))

    def test_reject_speculative_decoding(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(self._sa(speculative_algorithm="EAGLE"))
        self.assertIn("speculative decoding", str(ctx.exception))

    def test_rust_plain_dp_replicas_rejected_for_prefill_capable_launches(self):
        def check(mode, *, switch=False, dp_size=2, tp_size=1, attn_dp_size=1):
            sa = ServerArgs(
                model_path="dummy",
                served_model_name="model",
                disaggregation_mode=mode,
                disaggregation_transfer_backend="nixl",
                enable_pd_role_switch=switch,
                dp_size=dp_size,
                tp_size=tp_size,
                attn_dp_size=attn_dp_size,
                chunked_prefill_size=0,
            )
            sa.check_server_args()

        with envs.SGLANG_RUST_SERVER.override(True):
            with (
                self.subTest("plain Rust prefill"),
                self.assertRaisesRegex(ValueError, "every replica registers"),
            ):
                check("prefill")
            with (
                self.subTest("Rust switchable decode"),
                self.assertRaisesRegex(ValueError, "every replica registers"),
            ):
                check("decode", switch=True)
            with self.subTest("fixed Rust decode"):
                check("decode")
            with self.subTest("Rust attention DP switchable decode"):
                check("decode", switch=True, dp_size=1, tp_size=2, attn_dp_size=2)

        with self.subTest("Python switchable decode"):
            check("decode", switch=True)


# --- teardown: transfer-worker thread-leak fix + prefix-cache release (radix ON) ---
import threading  # noqa: E402
import time  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

import requests  # noqa: E402
import zmq  # noqa: E402

try:
    from sglang.srt.disaggregation.common.utils import (  # noqa: E402,F811
        FastQueue as _FQ,
    )
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager  # noqa: E402

    _HAS_MOONCAKE = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_MOONCAKE = False

try:
    _HAS_ROLE_SWITCH = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_ROLE_SWITCH = False


@unittest.skipUnless(_HAS_MOONCAKE, "mooncake not importable in this environment")
class TestMooncakeTeardownNoThreadLeak(unittest.TestCase):
    """teardown() must stop+join the transfer workers it started, so a P->D->P
    flip loop does not leak transfer threads per cycle."""

    def test_teardown_joins_transfer_workers(self):
        m = MooncakeKVManager.__new__(MooncakeKVManager)
        m.disaggregation_mode = DisaggregationMode.PREFILL
        m._stopped = False
        m.enable_trace = False
        m._worker_threads = []
        m.transfer_queues = [_FQ() for _ in range(3)]
        m.executors = [concurrent.futures.ThreadPoolExecutor(1) for _ in range(3)]
        m.server_socket = MagicMock()
        m._zmq_ctx = MagicMock()
        m._socket_lock = threading.Lock()
        m._socket_cache = {}
        m._monitor_cache = {}
        m.transport = MagicMock()
        m.request_status = MagicMock(spec=PPConsensusStore)
        # Built from KVArgs' own annotations: teardown walks several ptr/len
        # pairs, and hardcoding them here goes stale every time one is added.
        from sglang.srt.disaggregation.base.conn import KVArgs

        m.kv_args = SimpleNamespace(**{name: [] for name in KVArgs.__annotations__})
        for i, (q, ex) in enumerate(zip(m.transfer_queues, m.executors)):
            t = threading.Thread(
                target=m.transfer_worker, args=(q, ex, None, i), daemon=True
            )
            t.start()
            m._worker_threads.append(t)
        started = list(m._worker_threads)
        time.sleep(0.05)  # let workers park in FastQueue.get()
        for t in started:
            self.assertTrue(t.is_alive())

        MooncakeKVManager.teardown(m)

        for t in started:
            self.assertFalse(t.is_alive(), "transfer worker survived teardown (leak)")
        self.assertEqual(m._worker_threads, [])
        self.assertEqual(m.transfer_queues, [])
        self.assertEqual(m.executors, [])
        m.request_status.close.assert_called_once_with()


@unittest.skipUnless(_HAS_MOONCAKE, "mooncake not importable in this environment")
class TestMooncakeBootstrapThreadRobustness(unittest.TestCase):
    """The prefill bootstrap loop moved from a blocking recv_multipart() to a
    500ms poll + _stopped check (so teardown, i.e. a runtime role switch, can
    stop it). That loop runs on every mooncake PD instance, so pin the
    contract with real ZMQ traffic driven through the ABORT -> ABORT_ACK
    path: no message loss while idle or bursting, and prompt exit once
    _stopped is set. Unlike mori, the loop has no try/except around recv: a
    recv error terminates the thread (see test_recv_error_kills_thread).
    """

    class _FlakySocket(zmq.Socket):
        """Real PULL socket whose next recv can be forced to fail once,
        emulating a transient ZMQ error between poll() and recv()."""

        fail_next_recv = False

        def recv_multipart(self, *args, **kwargs):
            if type(self).fail_next_recv:
                type(self).fail_next_recv = False
                raise RuntimeError("transient recv failure")
            return super().recv_multipart(*args, **kwargs)

    def setUp(self):
        self._FlakySocket.fail_next_recv = False
        self._ctx = zmq.Context()
        sock = self._FlakySocket(self._ctx, zmq.PULL)
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        m = MooncakeKVManager.__new__(MooncakeKVManager)
        m._stopped = False
        m._worker_threads = []
        m.server_socket = sock
        # The receive path is gated on this flag: role switch must be on for
        # the poll-with-timeout loop these tests exercise.
        m.server_args = SimpleNamespace(enable_pd_role_switch=True)
        # Read by the receive loop; off keeps these tests on the plain ACK path.
        m.enable_deferred_decode_kv_release = False
        # ABORT for an unknown room takes the "ignoring" branch and still
        # ACKs, giving a side-effect-free probe of the receive loop.
        m.request_status = {}
        m._socket_send_locks = {}
        m._socket_lock = threading.Lock()
        m._connect = MagicMock()
        self.m = m
        self._push = self._ctx.socket(zmq.PUSH)
        self._push.connect(f"tcp://127.0.0.1:{port}")

    def tearDown(self):
        self.m._stopped = True
        for t in self.m._worker_threads:
            t.join(timeout=3.0)
        self._push.close(linger=0)
        self.m.server_socket.close(linger=0)
        self._ctx.destroy(linger=0)

    def _start(self):
        MooncakeKVManager.start_prefill_thread(self.m)
        (thread,) = self.m._worker_threads
        return thread

    def _send_abort(self, room):
        self._push.send_multipart(
            [b"ABORT", str(room).encode("ascii"), b"127.0.0.1", b"9999"]
        )

    def _wait_acks(self, n, timeout=10.0):
        send = self.m._connect.return_value.send_multipart
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if send.call_count >= n:
                return
            time.sleep(0.02)
        self.fail(f"expected {n} ABORT_ACKs, got {send.call_count}")

    def test_messages_processed_across_idle_poll_timeouts(self):
        self._start()
        self._send_abort(1)
        self._wait_acks(1)
        # Idle past a full poll timeout, then traffic must still flow: the
        # empty-poll -> continue path must not disturb the socket.
        time.sleep(0.8)
        self._send_abort(2)
        self._wait_acks(2)

    def test_no_message_loss_under_burst(self):
        self._start()
        n = 200
        for i in range(n):
            self._send_abort(i)
        # Two-step poll+recv must consume every queued message exactly once.
        self._wait_acks(n)

    def test_recv_error_kills_thread(self):
        # No try/except guards recv() in the mooncake loop (unlike mori): a
        # recv error terminates the thread and the loop stops processing.
        # Pin that contract so adding error handling stays a deliberate,
        # reviewed change rather than a silent behavior shift.
        thread = self._start()
        self._FlakySocket.fail_next_recv = True
        self._send_abort(3)
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive(), "bootstrap thread survived recv error")
        self.assertFalse(self._FlakySocket.fail_next_recv)  # fault consumed

    def test_exits_promptly_when_stopped_while_idle(self):
        thread = self._start()
        self.m._stopped = True
        # Poll timeout is 500ms, so the flag must be observed within ~1 cycle
        # (this is what keeps teardown / role switch from hanging).
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive(), "bootstrap thread leaked past stop")


class TestDPRoleSwitch(unittest.IsolatedAsyncioTestCase):
    async def test_all_workers_must_be_ready_before_switching(self):
        for dp_size, attn_dp_size in ((2, 1), (1, 2)):
            with self.subTest(dp_size=dp_size, attn_dp_size=attn_dp_size):
                await self._check_preflight(dp_size, attn_dp_size)

    async def test_insufficient_headroom_prevents_switching_all_workers(self):
        for dp_size, attn_dp_size in ((2, 1), (1, 2)):
            with self.subTest(dp_size=dp_size, attn_dp_size=attn_dp_size):
                await self._check_preflight(
                    dp_size, attn_dp_size, insufficient_memory=True
                )

    async def _check_preflight(self, dp_size, attn_dp_size, insufficient_memory=False):
        from sglang.srt.managers import tokenizer_control_mixin as control

        fixture = TestHandlePdRoleSwitch()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        self.addCleanup(fixture.doCleanups)
        schedulers = [fixture._scheduler(DisaggregationMode.PREFILL) for _ in range(2)]
        available_memory = [2.0, 2.0]
        for scheduler in schedulers:
            scheduler.device = "cuda"
            scheduler.tp_worker.get_decode_cuda_graph_bs.return_value = (
                [] if insufficient_memory else [1]
            )
        # The workers share this process's context, so each one's role is kept
        # here and published before its handler runs.
        roles = [DisaggregationMode.PREFILL.value] * len(schedulers)

        async def fanout(req):
            results = []
            for index, scheduler in enumerate(schedulers):
                rc.get_context().set_server_args(scheduler.server_args)
                rc.get_context().override("test.role", disaggregation_mode=roles[index])
                with patch.object(
                    role_switch,
                    "get_available_gpu_memory",
                    return_value=available_memory[index],
                ):
                    results.append(role_switch.handle_pd_role_switch(scheduler, req))
                roles[index] = rc.get_disagg().disaggregation_mode
            if req.prepare_only:
                for scheduler in schedulers:
                    scheduler.init_disaggregation.assert_not_called()
            return results

        manager = SimpleNamespace(
            server_args=SimpleNamespace(enable_pd_role_switch=True),
            auto_create_handle_loop=MagicMock(),
            pd_role_switch_communicator=AsyncMock(side_effect=fanout),
            record_config_updates=MagicMock(),
            disaggregation_mode=DisaggregationMode.PREFILL,
        )
        req = PdRoleSwitchReqInput(
            new_role="decode",
            decode_cuda_graph_memory_gb=1.0 if insufficient_memory else None,
        )
        with patch.object(
            control,
            "get_parallel",
            return_value=SimpleNamespace(
                dp_size=dp_size,
                attn_dp_size=attn_dp_size,
                num_dp_ranks=dp_size * attn_dp_size,
            ),
        ):
            if insufficient_memory:
                available_memory[1] = 0.5
            else:
                schedulers[1].is_fully_idle.return_value = False
            out = await control.TokenizerControlMixin.pd_role_switch(manager, req)
            self.assertFalse(out.success)
            self.assertTrue(out.safe_to_restore)
            self.assertIn(
                "insufficient" if insufficient_memory else "not idle", out.message
            )
            manager.pd_role_switch_communicator.assert_awaited_once()
            self.assertTrue(
                manager.pd_role_switch_communicator.call_args.args[0].prepare_only
            )
            manager.record_config_updates.assert_not_called()
            for scheduler in schedulers:
                scheduler.init_disaggregation.assert_not_called()
                scheduler.teardown_disaggregation.assert_not_called()
            self.assertEqual(roles, ["prefill"] * len(schedulers))

            available_memory[1] = 2.0
            schedulers[1].is_fully_idle.return_value = True
            out = await control.TokenizerControlMixin.pd_role_switch(manager, req)
            self.assertTrue(out.success)
            self.assertEqual(manager.disaggregation_mode, DisaggregationMode.DECODE)
            for scheduler in schedulers:
                scheduler.init_disaggregation.assert_called_once()
            self.assertEqual(roles, ["decode"] * len(schedulers))


class TestStartupDecodeGraphReuse(unittest.TestCase):
    def test_switch_reuses_startup_graph_or_captures_when_missing(self):
        from sglang.srt.managers.tp_worker import TpModelWorker
        from sglang.srt.model_executor import model_runner as mr

        for graph in (SimpleNamespace(capture_bs=[1, 2, 4]), None):
            with self.subTest(captured_at_startup=graph is not None):
                rc.reset_context()
                try:
                    rc.get_context().set_server_args(ServerArgs(model_path="dummy"))
                    runner = mr.ModelRunner.__new__(mr.ModelRunner)
                    runner.model = MagicMock()
                    runner.decode_cuda_graph_captured = False
                    runner.decode_cuda_graph_capture_bs = []
                    runner.init_decode_cuda_graph = MagicMock()
                    capture = SimpleNamespace(
                        eager_runner=MagicMock(),
                        prefill=SimpleNamespace(runner=None),
                        decode=SimpleNamespace(runner=graph),
                        memory_usage=None,
                        time_usage=None,
                    )
                    with (
                        patch.object(mr, "capture_cuda_graphs", return_value=capture),
                        patch.object(mr, "prebuild_deepep_v2_buffer"),
                    ):
                        runner.init_cuda_graphs()
                    worker = SimpleNamespace(model_runner=runner)
                    self.assertEqual(
                        TpModelWorker.get_decode_cuda_graph_bs(worker),
                        [1, 2, 4] if graph is not None else [],
                    )
                    runner.ensure_decode_cuda_graphs()
                    if graph is not None:
                        runner.init_decode_cuda_graph.assert_not_called()
                        self.assertIs(runner.decode_cuda_graph_runner, graph)
                    else:
                        runner.init_decode_cuda_graph.assert_called_once_with()
                finally:
                    rc.reset_context()


class _RecordingTransport:
    def __init__(self, *, fail=False):
        self.closed = 0
        self.fail = fail

    def close(self):
        if self.fail:
            raise RuntimeError("NIXL_ERR_BACKEND")
        self.closed += 1


class TestNixlRoleSwitchTeardown(CustomTestCase):
    def _make_manager(self, mode, *, transport=None):
        mgr = object.__new__(NixlKVManager)
        mgr.disaggregation_mode = mode
        mgr.server_args = SimpleNamespace(enable_pd_role_switch=True)
        mgr._stopped = False
        mgr._worker_threads = []
        mgr._staging_outstanding = {}
        mgr.request_status = MagicMock(spec=PPConsensusStore)
        mgr.transport = transport if transport is not None else _RecordingTransport()
        mgr._kv_packers = [object()]
        mgr._cp_slice_pack_buffers = [object()]
        mgr._dcp_pack_buffers = object()
        mgr._zmq_ctx = zmq.Context()
        mgr.server_socket = mgr._zmq_ctx.socket(zmq.PULL)
        mgr.rank_port = mgr.server_socket.bind_to_random_port("tcp://127.0.0.1")
        if mode == DisaggregationMode.PREFILL:
            mgr.transfer_queues = []
            mgr.kv_args = SimpleNamespace(gpu_id=0)
            mgr.enable_staging = False
        else:
            mgr._heartbeat_shutdown = threading.Event()
        self.addCleanup(self._cleanup, mgr)
        return mgr

    @staticmethod
    def _cleanup(mgr):
        mgr._stopped = True
        if mgr.disaggregation_mode == DisaggregationMode.PREFILL:
            for queue in mgr.transfer_queues:
                queue.put(None)
        for worker in mgr._worker_threads:
            worker.join(timeout=5)
        if not mgr._zmq_ctx.closed:
            mgr._zmq_ctx.destroy(linger=0)

    def test_teardown_closes_the_transport_and_frees_the_role(self):
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            with self.subTest(mode=mode):
                mgr = self._make_manager(mode)
                transport = mgr.transport
                mgr.teardown()
                self.assertEqual(transport.closed, 1)
                self.assertIsNone(mgr.transport)
                # Buffers registered through the transport must not outlive it.
                self.assertEqual(mgr._kv_packers, [])
                self.assertEqual(mgr._cp_slice_pack_buffers, [])
                self.assertIsNone(mgr._dcp_pack_buffers)
                mgr.request_status.close.assert_called_once_with()
                # The old rank port is closed, not left bound by the dead manager.
                ctx = zmq.Context()
                self.addCleanup(ctx.destroy, linger=0)
                ctx.socket(zmq.PULL).bind(f"tcp://127.0.0.1:{mgr.rank_port}")

    def test_teardown_deregisters_buffers_through_the_transport(self):
        mgr = self._make_manager(DisaggregationMode.PREFILL)
        agent = MagicMock()
        attach_nixl_transport(mgr, agent, kv=[0x1000], aux=[0x3000], peers=("peer",))
        mgr.teardown()
        agent.deregister_memory.assert_called()
        agent.remove_remote_agent.assert_called_once_with("peer")

    def test_teardown_keeps_the_role_serving_when_it_cannot_prove_quiescence(self):
        for cause in ("unsettled_transfer", "worker_does_not_stop"):
            with self.subTest(cause=cause):
                mgr = self._make_manager(DisaggregationMode.PREFILL)
                transport = mgr.transport
                packers = mgr._kv_packers
                release = threading.Event()
                self.addCleanup(release.set)
                if cause == "unsettled_transfer":
                    mgr._staging_outstanding = {7: 1}
                else:
                    stuck = threading.Thread(target=release.wait, daemon=True)
                    stuck.start()
                    mgr._worker_threads.append(stuck)
                with (
                    patch.object(nixl_conn, "NIXL_TEARDOWN_JOIN_TIMEOUT_S", 0.2),
                    self.assertRaises(RuntimeError),
                ):
                    mgr.teardown()
                self.assertEqual(transport.closed, 0)
                self.assertIs(mgr.transport, transport)
                self.assertEqual(mgr._kv_packers, packers)
                self.assertFalse(mgr._zmq_ctx.closed)
                mgr.request_status.close.assert_not_called()

    def test_teardown_keeps_the_buffers_when_the_transport_cannot_close(self):
        failing = _RecordingTransport(fail=True)
        mgr = self._make_manager(DisaggregationMode.PREFILL, transport=failing)
        packers = mgr._kv_packers
        with self.assertRaisesRegex(RuntimeError, "NIXL_ERR_BACKEND"):
            mgr.teardown()
        # Freeing a buffer the transport may still hold is what close() prevents.
        self.assertIs(mgr.transport, failing)
        self.assertEqual(mgr._kv_packers, packers)
        self.assertFalse(mgr._zmq_ctx.closed)

    def test_teardown_stops_every_thread_that_uses_the_socket(self):
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            with self.subTest(mode=mode):
                mgr = self._make_manager(mode)
                before = set(threading.enumerate())
                if mode == DisaggregationMode.PREFILL:
                    mgr.transfer_queues = [FastQueue() for _ in range(2)]
                    mgr._start_transfer_workers()
                    mgr._start_bootstrap_thread()
                else:
                    mgr._start_decode_listener_thread()
                    mgr.heartbeat_interval = 3600
                    mgr.connection_lock = threading.Lock()
                    mgr.prefill_info_table = {}
                    mgr._start_heartbeat_checker_thread()
                started = set(threading.enumerate()) - before
                self.assertEqual(started, set(mgr._worker_threads))
                time.sleep(0.1)  # let each worker park in recv or queue.get
                self.assertTrue(all(thread.is_alive() for thread in started))
                with patch.object(threading, "excepthook") as thread_crash:
                    mgr.teardown()
                self.assertFalse(any(thread.is_alive() for thread in started))
                thread_crash.assert_not_called()

    def test_transfer_workers_are_tracked_for_teardown(self):
        mgr = self._make_manager(DisaggregationMode.PREFILL)
        mgr.transfer_queues = [FastQueue() for _ in range(3)]
        with patch.object(nixl_conn, "run_on_device"):
            # An untracked worker could still be mid-transfer when the role is freed.
            mgr._start_transfer_workers()
        self.assertEqual(len(mgr._worker_threads), 3)
        mgr.teardown()
        self.assertFalse(any(worker.is_alive() for worker in mgr._worker_threads))

    def test_teardown_refuses_before_releasing_anything_after_unproven_writes(self):
        mgr = self._make_manager(DisaggregationMode.PREFILL)
        transport = mgr.transport
        mgr._unproven_writes = True

        with self.assertRaisesRegex(RuntimeError, "cannot prove"):
            mgr.teardown()

        self.assertEqual(transport.closed, 0)
        self.assertIs(mgr.transport, transport)
        self.assertFalse(mgr._zmq_ctx.closed)
        mgr.request_status.close.assert_not_called()

    def test_teardown_joins_a_heartbeat_still_inside_its_probe(self):
        """A probe already sent cannot be interrupted. Teardown must wait for
        it and the late failure result must not evict the pooled peer."""

        class DelayedProbe(BaseHTTPRequestHandler):
            def do_GET(self):
                self.server.probe_entered.set()
                self.server.release_probe.wait(timeout=10)
                self.send_response(500)
                self.end_headers()

            def log_message(self, *_args):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), DelayedProbe)
        httpd.probe_entered = threading.Event()
        httpd.release_probe = threading.Event()
        httpd_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        httpd_thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        mgr = self._make_manager(DisaggregationMode.DECODE)
        addr = f"127.0.0.1:{httpd.server_address[1]}"
        mgr.heartbeat_interval = 0.01
        mgr.connection_lock = threading.Lock()
        mgr.connection_pool = {
            f"{addr}_0_0_0": [{"rank_ip": "127.0.0.1", "rank_port": 6000}]
        }
        mgr.prefill_info_table = {addr: object()}
        mgr.addr_to_rooms_tracker = {}
        mgr.heartbeat_failures = {}
        mgr.max_failures = 1
        mgr.session_pool_lock = threading.Lock()
        session = requests.Session()
        self.addCleanup(session.close)
        mgr.session_pool = {addr: session}
        mgr._on_heartbeat_success = MagicMock()
        node_failure = MagicMock()
        mgr._handle_node_failure = node_failure
        heartbeat = mgr._start_heartbeat_checker_thread()
        self.assertTrue(httpd.probe_entered.wait(timeout=5))

        done = threading.Event()
        errors = []

        def run_teardown():
            try:
                mgr.teardown()
            except BaseException as exc:  # pragma: no cover - assertion below
                errors.append(exc)
            finally:
                done.set()

        worker = threading.Thread(target=run_teardown)
        worker.start()
        # Teardown has asked the heartbeat to stop and is now blocked joining it,
        # which is still inside the probe: nothing may be released meanwhile.
        self.assertTrue(mgr._heartbeat_shutdown.wait(timeout=5))
        self.assertFalse(done.is_set())
        httpd.release_probe.set()
        self.assertTrue(done.wait(timeout=10))
        worker.join(timeout=5)

        self.assertEqual(errors, [])
        self.assertFalse(heartbeat.is_alive())
        node_failure.assert_not_called()
        self.assertEqual(mgr.heartbeat_failures, {})
        self.assertIn(addr, mgr.session_pool)
        self.assertIn(f"{addr}_0_0_0", mgr.connection_pool)

    def test_role_switch_gate_accepts_nixl(self):
        mgr = object.__new__(NixlKVManager)
        mgr.enable_staging = False
        scheduler = SimpleNamespace(
            server_args=SimpleNamespace(enable_pd_role_switch=True),
            _pd_role_switch_unhealthy=False,
            _pd_role_switch_in_progress=False,
            disaggregation_mode=DisaggregationMode.PREFILL,
            disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=mgr),
        )
        self.assertIsNone(role_switch._reject_reason(scheduler, "decode"))


if __name__ == "__main__":
    unittest.main()

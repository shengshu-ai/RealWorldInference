"""Configuration loading and Ctrl+C / SIGTERM cleanup."""

import argparse
import asyncio
import contextlib
import signal

from utils.logging_utils import attach_file_log, setup_logger

logger = setup_logger("SlaveAgent")


def main():
    parser = argparse.ArgumentParser(description="Direct robot slave", allow_abbrev=False)
    parser.add_argument("--config", required=True, help="Robot configuration (.py)")
    args = parser.parse_args()

    from configs import load_py_config
    from slave.agent import SlaveAgent

    config = load_py_config(args.config)
    log_file = (config.get("runtime") or {}).get("log_file")
    if log_file:
        attach_file_log(log_file)
    asyncio.run(run_agent(SlaveAgent(config)))


async def run_agent(agent) -> None:
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    reason = "run_exit"

    def request_stop(signame: str) -> None:
        nonlocal reason
        reason = signame
        stop_event.set()

    def install_signal_handlers() -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, request_stop, sig.name)

    agent.set_process_hooks(install_signal_handlers)
    install_signal_handlers()
    run_task = asyncio.create_task(agent.run())
    stop_task = asyncio.create_task(stop_event.wait())
    try:
        done, _ = await asyncio.wait((run_task, stop_task), return_when=asyncio.FIRST_COMPLETED)
        if run_task in done:
            await run_task
    finally:
        try:
            await agent.shutdown(reason)
        finally:
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.remove_signal_handler(sig)
            stop_task.cancel()
            run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_task
            with contextlib.suppress(asyncio.CancelledError):
                await run_task

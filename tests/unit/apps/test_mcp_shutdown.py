import asyncio

from chief_of_staff.apps.mcp.shutdown import SingleFlightShutdown


async def test_concurrent_callers_share_one_cleanup():
    release = asyncio.Event()
    calls: list[str] = []
    done_at_return: list[bool] = []

    async def drain():
        calls.append("drain")
        await release.wait()

    async def close():
        calls.append("close")

    shutdown = SingleFlightShutdown(drain, close)

    async def caller():
        await shutdown.run()
        done_at_return.append("close" in calls)

    first = asyncio.create_task(caller())
    await asyncio.sleep(0)
    second = asyncio.create_task(caller())
    await asyncio.sleep(0.01)
    assert not first.done()
    assert not second.done()  # the second caller must wait for the first cleanup

    release.set()
    await asyncio.gather(first, second)
    assert calls == ["drain", "close"]
    assert done_at_return == [True, True]


async def test_close_runs_even_if_drain_raises():
    closed = []

    async def drain():
        raise RuntimeError("drain failed")

    async def close():
        closed.append(True)

    await SingleFlightShutdown(drain, close).run()
    assert closed == [True]


async def test_cancelling_one_caller_does_not_abort_cleanup():
    release = asyncio.Event()
    closed = []

    async def drain():
        await release.wait()

    async def close():
        closed.append(True)

    shutdown = SingleFlightShutdown(drain, close)
    waiter = asyncio.create_task(shutdown.run())
    await asyncio.sleep(0.01)
    waiter.cancel()
    release.set()
    await shutdown.run()
    assert closed == [True]

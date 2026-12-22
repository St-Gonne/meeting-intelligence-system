# Two GPU guardian challenges for contributors

Prepared by Codex from a review of the public application.

MeetingIntel runs GPU work under a separate guardian process. The guardian holds an exclusive operating-system lock while a command runs and checks that its worker group has stopped and the configured model services are empty before handing over. The file `gpu.owner.json` records an acquisition and can outlive it. A fresh nonblocking lock attempt through an independently opened descriptor can tell a test whether another process holds the lock at that instant. Deleting or replacing the lock file would invalidate the test because two callers could then lock different inodes. [Guardian acquisition](../app/gpu_lock.py#L253-L300) · [Existing stale-metadata and stable-inode tests](../app/test_gpu_lock.py#L87-L97)

## 1. Give a supervised command an optional deadline

Start with [issue #21](https://github.com/St-Gonne/meeting-intelligence-system/issues/21).

Today, `wait_seconds` bounds the wait for admission. Once the guardian starts the command, it watches for worker exit, a shutdown request or the caller disconnecting. A connected caller can wait indefinitely for a stalled worker. Add an optional elapsed-time limit for a command that needs one. Keep the default unlimited so that a legitimate long job can finish. A deadline should be enforced by the guardian using a monotonic clock, including when the worker stops responding. [Guardian worker loop](../app/gpu_lock.py#L313-L339) · [Session command interface](../app/gpu_lock.py#L414-L423) · [MeetingIntel command adapter](../app/meetingintel_gpu.py#L57-L67)

Build a test using a temporary lock file and local HTTP stubs. Have a disposable worker spawn a descendant in its foreground process group. Let the descendant ignore the initial termination signal. Have both processes signal readiness through the harness, then hold the worker open past a short test deadline. Give the harness its own longer timeout so a regression produces a bounded failure.

The caller should receive an identifiable timeout outcome. Verify that both processes have exited and an independent caller can acquire the same lock after cleanup succeeds. Repeat with a stub reporting uncertain cleanup and verify that the next caller is deferred until the stub recovers. Include a worker that finishes shortly before the deadline, a caller that disconnects and a run with the deadline omitted. Check that normal worker exit codes survive successful cleanup and that waiting for admission does not consume the command's execution budget.

## 2. Make cleanup acknowledgement and lock handover agree

Start with [issue #22](https://github.com/St-Gonne/meeting-intelligence-system/issues/22).

The guardian checks cleanup and sends its reply, then checks cleanup again in a `finally` block before closing its lock descriptor. If the first check succeeds and the second finds an unavailable service, the final loop can retain the lock. The branch that normally detaches the guardian's standard streams runs when the *first* check fails. A caller waiting for the guardian has a five-second exit timeout. This sequence suggests a case where a wrapper still waiting for pipe EOF can hang after its immediate child exits. Establish the behavior with a regression test. [Cleanup reply and final lock close](../app/gpu_lock.py#L340-L379) · [Caller shutdown](../app/gpu_lock.py#L424-L436)

Extend the existing pipe-closure test with a stub that switches state at a known request boundary. First admit a no-op worker and allow the initial cleanup check to succeed. Make the next check unavailable and keep it unavailable until the test releases a latch. Start the CLI with captured stdout and stderr. Observe the immediate process exit, the time at which both streams reach EOF, and whether a second caller can acquire the lock. These are three separate observations. [Fake service and cleanup tests](../app/test_gpu_lock.py#L22-L47) · [Existing pipe-closure case](../app/test_gpu_lock.py#L121-L140)

Define one point at which cleanup is complete and a successful handover can be acknowledged. While cleanup is uncertain, the caller should receive exit 75 and both captured streams should close promptly while the guardian retains exclusive ownership. Once recovery is verified, a second caller should acquire the original lock file. Keep the existing restriction on which models a guardian may unload.

For either contribution, exercise one fake endpoint for standalone mode and two for shared mode. Run the focused tests on macOS and Linux using disposable workers, temporary files and loopback stubs. Include the failing observation before the change and the successful handover afterward. Record which platforms and modes you exercised. These cases require no model downloads, recordings or access to a running MeetingIntel installation.

## Run the existing starting tests

```sh
python3 scripts/test_public.py test_gpu_lock test_meetingintel_gpu test_meetingintel_canary
```

These 40 existing tests passed on macOS during this review. They do not yet
reproduce or resolve the two challenges above. Use the test environment described
in [Contributing](../CONTRIBUTING.md). A new regression should first demonstrate
the behavior it is intended to change.

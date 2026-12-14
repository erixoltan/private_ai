"""Runs in the child process: confine this process, then become the command.

Linux only. It needs no privileges and no helper programs, only what the
kernel gives every user. Three layers, all inherited by whatever the command
starts and none of which can be taken off again:

* Landlock limits files to a list: some places can be read, fewer can be
  changed, and everything else does not exist for the command.
* A network of its own. Where the kernel lets an ordinary user make one (a
  network namespace), the command gets a network with nothing in it but
  itself: it can listen on and connect to 127.0.0.1, which is its own and not
  the machine's, and nothing else is there to reach. Where that is not
  allowed, no socket can be made at all.
* A seccomp filter refuses every kind of socket other than those. Above all
  that means Unix sockets, which would otherwise reach the services of the
  desktop and of the machine (D-Bus, an SSH agent, Docker) past everything
  else here.

If any step fails the command is not run (exit status 126).
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import platform
import socket
import struct
import sys

SYS_LANDLOCK_CREATE_RULESET, SYS_LANDLOCK_ADD_RULE, SYS_LANDLOCK_RESTRICT_SELF = 444, 445, 446
PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 38, 22, 2
CLONE_NEWUSER, CLONE_NEWNET = 0x10000000, 0x40000000

FS_EXECUTE, FS_WRITE_FILE, FS_READ_FILE, FS_READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
FS_REFER, FS_TRUNCATE, FS_IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
FS_V1 = (1 << 13) - 1
FS_FILE_RIGHTS = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV
FS_READ = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR

# machine -> (its AUDIT_ARCH value, the number of its socket call). io_uring_setup is 425 on both.
ARCH = {"x86_64": (0xC000003E, 41), "aarch64": (0xC00000B7, 198)}
SYS_IO_URING_SETUP = 425

libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long


class SandboxError(Exception):
    pass


class Fprog(ctypes.Structure):  # struct sock_fprog
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def landlock_abi() -> int:
    """The version of Landlock the running kernel has, or 0."""
    version = libc.syscall(SYS_LANDLOCK_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    return version if version > 0 else 0


def supported() -> tuple[bool, str]:
    if not sys.platform.startswith("linux"):
        return False, "it needs Linux"
    if platform.machine() not in ARCH:
        return False, f"it does not support {platform.machine()} processors"
    if not landlock_abi():
        return False, "this kernel does not offer Landlock"
    return True, ""


def _add_rule(ruleset: int, path: str, access: int) -> None:
    if os.path.islink(path):
        return  # what it points to is allowed, or not, under its own name
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError:
        return  # not there: no rule, so no access
    try:
        if not os.path.isdir(path):
            access &= FS_FILE_RIGHTS
        if not access:
            return
        attr = struct.pack("<Qi", access, fd)  # struct landlock_path_beneath_attr
        if libc.syscall(SYS_LANDLOCK_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(1), ctypes.c_char_p(attr), ctypes.c_uint32(0)):
            raise SandboxError(f"landlock_add_rule({path}): {os.strerror(ctypes.get_errno())}")
    finally:
        os.close(fd)


def _grant_around(ruleset: int, folder: str, hidden: set[str], access: int) -> None:
    """Allow `access` to everything in folder except the hidden paths in it.

    Landlock rules only add, so an exception is made by allowing each
    neighbour of a hidden path in place of the folder that holds them. The
    cost: nothing new can be made directly in a folder that holds one, and
    such a folder cannot be listed, since the right to list it would reach
    down into the hidden path and give away the names in there. What is in
    it can still be opened by name."""
    if folder in hidden:
        return
    if not any(h.startswith(folder.rstrip("/") + "/") for h in hidden):
        _add_rule(ruleset, folder, access)
        return
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return
    for entry in entries:
        if entry.is_symlink():
            continue
        if entry.is_dir():
            _grant_around(ruleset, entry.path, hidden, access)
        elif entry.path not in hidden:
            _add_rule(ruleset, entry.path, access)


def apply_landlock(spec: dict) -> None:
    abi = landlock_abi()
    if not abi:
        raise SandboxError("Landlock is not available")
    fs = FS_V1 | (FS_REFER if abi >= 2 else 0) | (FS_TRUNCATE if abi >= 3 else 0) | (FS_IOCTL_DEV if abi >= 5 else 0)
    # With no network of its own, TCP is also refused here, and no rule allows any.
    net = 3 if abi >= 4 and spec["network"] != "own" else 0
    scoped = 3 if abi >= 6 else 0  # abstract Unix sockets and signals stay inside
    attr = struct.pack("<QQQ", fs, net, scoped)
    size = 8 if abi < 4 else 16 if abi < 6 else 24
    ruleset = libc.syscall(SYS_LANDLOCK_CREATE_RULESET, ctypes.c_char_p(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if ruleset < 0:
        raise SandboxError(f"landlock_create_ruleset: {os.strerror(ctypes.get_errno())}")
    hidden = set(spec["hidden"])
    for path in spec["read"]:
        _grant_around(ruleset, path, hidden, FS_READ & fs)
    for path in spec["write"]:
        _grant_around(ruleset, path, hidden, fs)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
        raise SandboxError("prctl(NO_NEW_PRIVS) failed")
    if libc.syscall(SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0)):
        raise SandboxError(f"landlock_restrict_self: {os.strerror(ctypes.get_errno())}")
    os.close(ruleset)


def own_network() -> None:
    """Move this process to a network that holds only itself, with 127.0.0.1 working."""
    uid, gid = os.getuid(), os.getgid()
    if libc.unshare(CLONE_NEWUSER | CLONE_NEWNET):
        raise SandboxError(f"unshare: {os.strerror(ctypes.get_errno())}")
    # Making a network needs a user namespace; in it we stay who we were.
    for name, text in (("setgroups", "deny"), ("uid_map", f"{uid} {uid} 1"), ("gid_map", f"{gid} {gid} 1")):
        with open(f"/proc/self/{name}", "w") as f:
            f.write(text)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:  # bring the loopback interface up
        flags = struct.unpack("16sH", fcntl.ioctl(s, 0x8913, struct.pack("16sH", b"lo", 0)))[1]  # SIOCGIFFLAGS
        fcntl.ioctl(s, 0x8914, struct.pack("16sH", b"lo", flags | 1))  # SIOCSIFFLAGS, IFF_UP


def apply_seccomp(network: str) -> None:
    """Refuse sockets (all of them, or all but internet ones on a network of its
    own) and io_uring, which can make them unseen; end anything that calls the
    kernel in another machine's convention to get round this."""
    arch, sys_socket = ARCH[platform.machine()]
    LD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, KILL, ERRNO = 0x7FFF0000, 0x80000000, 0x00050000
    EACCES, ENOSYS = 13, 38

    def ins(code, jt, jf, k):
        return struct.pack("<HBBI", code, jt, jf, k)

    prog = [
        ins(LD, 0, 0, 4),  # seccomp_data.arch
        ins(JEQ, 1, 0, arch),
        ins(RET, 0, 0, KILL),
        ins(LD, 0, 0, 0),  # seccomp_data.nr
        ins(JGE, 0, 1, 0x40000000),  # the x32 calls
        ins(RET, 0, 0, KILL),
        ins(JEQ, 0, 1, SYS_IO_URING_SETUP),
        ins(RET, 0, 0, ERRNO | ENOSYS),
        ins(JEQ, 1, 0, sys_socket),
        ins(RET, 0, 0, ALLOW),
    ]
    if network == "own":
        prog += [
            ins(LD, 0, 0, 16),  # seccomp_data.args[0]: the address family
            ins(JEQ, 1, 0, socket.AF_INET),
            ins(JEQ, 0, 1, socket.AF_INET6),
            ins(RET, 0, 0, ALLOW),
        ]
    prog.append(ins(RET, 0, 0, ERRNO | EACCES))
    code = ctypes.create_string_buffer(b"".join(prog))
    fprog = Fprog(len(prog), ctypes.cast(code, ctypes.c_void_p))
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
        raise SandboxError("prctl(NO_NEW_PRIVS) failed")
    if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0):
        raise SandboxError(f"seccomp: {os.strerror(ctypes.get_errno())}")


def probe() -> None:
    """Say which kind of network a command would get here: own or none."""
    try:
        own_network()
        print("own")
    except (SandboxError, OSError):
        print("none")


def main(argv: list[str] | None = None) -> None:
    argv = argv or sys.argv[1:]
    if argv == ["probe"]:
        return probe()
    spec, command = json.loads(argv[0]), argv[1]
    try:
        os.chdir(spec["cwd"])
        if spec["network"] == "own":
            own_network()
        apply_landlock(spec)
        apply_seccomp(spec["network"])
    except (SandboxError, OSError, KeyError) as e:
        sys.stderr.write(f"private-ai: the sandbox could not be set up, so the command was not run: {e}\n")
        os._exit(126)
    os.execve(spec["shell"], [spec["shell"], "-c", command], spec["env"])

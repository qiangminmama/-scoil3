"""Tiny TCP forwarder that egresses through a specific local interface.

The workstation routes 0.0.0.0/0 through a sing-box TUN which silently drops
some destinations. Binding the outbound socket to the physical NIC bypasses it.
Used only for deploy/ops SSH tunnels; not part of the product runtime.

Usage: python tools/netbridge.py <listen_port> <dest_host> <dest_port> [bind_ip]
"""
from __future__ import annotations

import socket
import sys
import threading

LISTEN_HOST = "127.0.0.1"


def pump(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except Exception:  # noqa: BLE001 - a dead peer must never kill the bridge
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except Exception:  # noqa: BLE001
                pass


def handle(client: socket.socket, dest: tuple[str, int], bind_ip: str | None) -> None:
    upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if bind_ip:
            upstream.bind((bind_ip, 0))
        upstream.connect(dest)
    except OSError as exc:
        print(f"upstream {dest} failed: {exc}", flush=True)
        client.close()
        upstream.close()
        return
    threading.Thread(target=pump, args=(client, upstream), daemon=True).start()
    threading.Thread(target=pump, args=(upstream, client), daemon=True).start()


def main() -> None:
    listen_port = int(sys.argv[1])
    dest = (sys.argv[2], int(sys.argv[3]))
    bind_ip = sys.argv[4] if len(sys.argv) > 4 else None
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((LISTEN_HOST, listen_port))
    server.listen(64)
    print(f"bridge 127.0.0.1:{listen_port} -> {dest[0]}:{dest[1]} via {bind_ip}", flush=True)
    while True:
        client, _ = server.accept()
        threading.Thread(target=handle, args=(client, dest, bind_ip), daemon=True).start()


if __name__ == "__main__":
    main()

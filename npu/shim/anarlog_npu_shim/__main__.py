"""Run the shim on IPv4 loopback."""

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Anarlog STT shim")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run("anarlog_npu_shim.app:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()

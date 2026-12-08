"""CLI parsing: every subcommand resolves and produces a Namespace."""

from __future__ import annotations

import pytest

from svtrv2.cli.parser import build_parser


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "--data", "x", "--model", "base"],
        ["val", "--ckpt", "c.pth", "--data", "x"],
        ["predict", "--ckpt", "c.pth", "--source", "x"],
        ["predict-onnx", "--release", "r", "--source", "x"],
        ["export", "--ckpt", "c.pth"],
        ["export", "--ckpt", "c.pth", "--all"],
        ["info", "--model", "nano"],
        ["bins", "--data", "x"],
        ["doctor", "x"],
        ["check", "c.pth"],
    ],
)
def test_subcommands_parse(argv):
    parser = build_parser()
    args = parser.parse_args(argv)
    assert args.command == argv[0]


def test_version_flag():
    parser = build_parser()
    args = parser.parse_args(["--version"])
    assert args.version is True

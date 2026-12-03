"""Probe structured Prepare errors at the ACLNN workspace query."""

import argparse
import ctypes
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from aclnn_error_probe import _CallContext, runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args()

    api = runtime()
    import torch
    import torch_npu  # noqa: F401

    device = torch.device(f"npu:{options.device}")
    torch.npu.set_device(device)
    method = api.symbol("aclnnChunkGatedDeltaRuleFwdPrepareGetWorkspaceSize")
    pointer = ctypes.c_void_p
    method.argtypes = (
        [pointer] * 9
        + [ctypes.c_int64, ctypes.c_bool, ctypes.c_bool, ctypes.c_bool]
        + [pointer] * 9
        + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(pointer)]
    )
    method.restype = ctypes.c_int

    cases = (
        (32, False, False, "chunkSize", "must be 64"),
        (64, False, True, "dtBiasOptional", "requires aLogOptional"),
        (64, True, False, "betaEff", "allowNegEigval requires betaEff"),
    )
    for chunk_size, allow_negative, with_bias, parameter, constraint in cases:
        context = _CallContext(api, device)
        try:
            qkv = torch.zeros((1, 1, 64, 128), dtype=torch.bfloat16, device=device)
            gate = torch.zeros((1, 1, 64), dtype=torch.float32, device=device)
            output_a = torch.empty((1, 1, 64, 64), dtype=torch.bfloat16, device=device)
            data = context.tensor(qkv, "qkv", acl_format_override=2)
            scalars = context.tensor(gate, "gate", acl_format_override=2)
            inverse = context.tensor(output_a, "aOut", acl_format_override=2)
            bias = None
            if with_bias:
                tensor = torch.zeros(1, dtype=torch.float32, device=device)
                bias = context.tensor(tensor, "dtBiasOptional", acl_format_override=2)
            workspace, executor = ctypes.c_uint64(), ctypes.c_void_p()
            api._recent_error_message()
            status = method(
                data, data, data, scalars, scalars, None, bias, None, None,
                chunk_size, allow_negative, False, True,
                scalars, data, data, inverse, None, None, None, None, None,
                ctypes.byref(workspace), ctypes.byref(executor),
            )
            message = api._recent_error_message()
            if status != 161002 or workspace.value or executor.value:
                raise AssertionError(f"{parameter}: expected rejection without an executor, got {status}: {message}")
            if parameter not in message or constraint not in message or not re.search(r"\bEZ\d{4}\b", message):
                raise AssertionError(f"{parameter}: missing the structured error or constraint: {message}")
            print(f"PASS {parameter}: {status}")
        finally:
            context.destroy()


if __name__ == "__main__":
    main()

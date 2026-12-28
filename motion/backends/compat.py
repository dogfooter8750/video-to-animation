# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Temporary TorchScript entry points for the two hash-pinned upstream loaders."""
import os
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace


def _any_folder(load):
    """TorchScript's C++ reader cannot open a path with non-English characters on Windows.
    Open such a file in Python and pass the stream; English paths go through unchanged."""
    def opened(f, *args, **kwargs):
        if isinstance(f, (str, os.PathLike)) and not os.fspath(f).isascii():
            with open(f, "rb") as stream:
                return load(stream, *args, **kwargs)
        return load(f, *args, **kwargs)

    return opened


@contextmanager
def torchscript(torch):
    # The pinned PyTorch 2.16 wheel still ships these implementations but
    # removed their public aliases. Both upstream releases use the aliases.
    from torch.jit._serialization import load
    from torch.jit._script import script

    missing = object()
    saved = {name: getattr(torch.jit, name, missing) for name in ("load", "script")}
    try:
        torch.jit.load = _any_folder(load if saved["load"] is missing else saved["load"])
        if saved["script"] is missing:
            torch.jit.script = script
        yield
    finally:
        for name, value in saved.items():
            if value is not missing:
                setattr(torch.jit, name, value)
            elif hasattr(torch.jit, name):
                delattr(torch.jit, name)


@contextmanager
def without_compiler():
    """Leave PyTorch's compiler out while the body model is opened. Nothing here compiles.

    torchvision, roma, Lightning and DINOv3 each take a name from it or set an option, and that loads all of it, with
    SymPy: a quarter of the modules and half the work of the imports. An `import torch._dynamo` later gets the real one."""
    name = "torch._dynamo"
    if name in sys.modules:
        yield
        return
    compiler, utils = ModuleType(name), ModuleType(name + ".utils")
    compiler.config, compiler.utils = SimpleNamespace(), utils
    compiler.disable = compiler.allow_in_graph = lambda function=None, *args, **kwargs: function or (lambda function: function)
    compiler.OptimizedModule = type("OptimizedModule", (), {})
    utils.is_compile_supported = lambda device: False
    sys.modules.update({name: compiler, utils.__name__: utils})
    try:
        yield
    finally:
        del sys.modules[name], sys.modules[utils.__name__]


@contextmanager
def cuda_calls(torch, device):
    """The pinned body model sends a grid to the card with `.cuda()`. On another `device` that means this one."""
    if device == "cuda":
        yield
        return
    torch.Tensor.cuda = lambda tensor, *args, **kwargs: tensor.to(device)       # over the one it inherits
    try:
        yield
    finally:
        del torch.Tensor.cuda


def on_processor(torch, head, device):
    """Keep MHR, the skeleton and skin behind the body model, on the processor while the rest goes to `device`.

    It adds up the turns of the joints in FP64, which Metal does not have. What goes in and comes out is moved."""
    mhr = head.mhr
    del head.mhr                    # it is no part of the model any more, so nothing moves it

    def forward(*values):
        return tuple(value.to(device) for value in mhr(*(value.cpu() for value in values)))
    head.mhr = forward

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Temporary TorchScript entry points for the two hash-pinned upstream loaders."""
from contextlib import contextmanager


@contextmanager
def torchscript(torch):
    # The pinned PyTorch 2.16 wheel still ships these implementations but
    # removed their public aliases. Both upstream releases use the aliases.
    from torch.jit._serialization import load
    from torch.jit._script import script

    missing = []
    try:
        for name, fn in (("load", load), ("script", script)):
            if not hasattr(torch.jit, name):
                setattr(torch.jit, name, fn)
                missing.append(name)
        yield
    finally:
        for name in missing:
            delattr(torch.jit, name)

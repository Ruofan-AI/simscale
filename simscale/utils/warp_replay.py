"""Replay recorded CPU Warp launches instead of packing their arguments on every call.

On the CPU, ``wp.launch`` spends most of its time in Python packing arguments (tens of
microseconds for a kernel with many arrays), far longer than the kernel runs on one
environment. Code that launches the same kernels on the same preallocated buffers every
physics step can record each launch once (``record_cmd=True``) and replay it. A recorded
launch holds its arrays' data pointers and its scalars' values, so it is valid exactly
while those are unchanged: the cache key holds both, and the cache keeps the arguments
alive so an object id in a key cannot be reused. Any other argument (or keyword) runs a
plain launch, and so does a kernel that keeps getting new arguments (fresh tensors each
call), once it has recorded ``MAX_VARIANTS`` launches.
"""

import contextlib
import numbers

import torch
import warp

MAX_VARIANTS = 8


def _argument_key(value):
    if value is None:
        return None
    if isinstance(value, warp.array):
        return ("warp", id(value), value.ptr)
    if isinstance(value, torch.Tensor):
        return ("torch", id(value), value.data_ptr())
    if isinstance(value, numbers.Integral):
        return (type(value), int(value))
    if isinstance(value, numbers.Real):
        return (type(value), float(value).hex())  # bit-exact, and NaN equals itself
    raise TypeError


class _ReplayingWarp:
    """Stands in for a module's ``warp`` import: ``launch`` replays, everything else is Warp's."""

    def __init__(self, launches):
        self._launches = launches

    def __getattr__(self, name):
        return getattr(warp, name)

    def launch(self, kernel, dim, inputs=(), outputs=(), device=None, **kwargs):
        try:
            if kwargs:
                raise TypeError
            key = (kernel, dim if isinstance(dim, int) else tuple(dim), str(device),
                   *map(_argument_key, inputs), "|", *map(_argument_key, outputs))
        except TypeError:
            return warp.launch(kernel, dim, inputs, outputs, device=device, **kwargs)
        entry = self._launches.get(key)
        if entry is None:
            variants = self._launches.setdefault(kernel, 0)
            if variants >= MAX_VARIANTS:
                return warp.launch(kernel, dim, inputs, outputs, device=device)
            self._launches[kernel] = variants + 1
            command = warp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, device=device, record_cmd=True)
            entry = self._launches[key] = (command, tuple(inputs), tuple(outputs))
        entry[0].launch()


@contextlib.contextmanager
def replayed_launches(launches, *modules):
    """Inside the block, launches made by ``modules`` (each imports ``warp as wp``) replay from ``launches``.

    ``launches`` is the caller's cache (a dict), kept for the life of the buffers it records.
    """
    proxy = _ReplayingWarp(launches)
    previous = [module.wp for module in modules]
    for module in modules:
        module.wp = proxy
    try:
        yield
    finally:
        for module, wp in zip(modules, previous):
            module.wp = wp

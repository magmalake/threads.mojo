"""Shared FFI vocabulary: the opaque pointer type every `threads` entry point
speaks, and the C NULL convention.

`pthread_create` hands the start routine a `void *`, so every callable that
crosses a thread boundary in this library has the shape

```mojo
def (Pointer[UInt8, MutUnsafeUntrackedOrigin]) thin -> Pointer[UInt8, MutUnsafeUntrackedOrigin]
```

`OpaquePtr` is that pointer type. It is deliberately a byte pointer rather than
a `void`-like: Mojo has no `void`, and a byte pointer is what you want anyway
when the context is a hand-laid-out block of cells.

The C functions themselves are declared in the `libc` package, which the other
magmalake libraries use too: Mojo builds a program only if every declaration of
a C function in it is the same.
"""


comptime OpaquePtr = Pointer[UInt8, MutUnsafeUntrackedOrigin]
"""The `void *` of this library: what a thread start routine takes and returns,
and what `parallel_for` passes to every task as its shared context."""

comptime I64Ptr = Pointer[Int64, MutUnsafeUntrackedOrigin]
"""Pointer to a naturally aligned 64-bit cell — the unit every atomic in
`threads.atomic` operates on."""

comptime NULL: Int = 0
"""C `NULL` as an address, for callers with a C function that takes one as an
`Int`. Nothing here uses it."""


@always_inline
def opaque_ptr(address: Int) -> OpaquePtr:
    """Rebuild an `OpaquePtr` from a raw address.

    Args:
        address: The address, e.g. from `Int(some_pointer)` or a cell that a
            worker reads out of its context block.

    Returns:
        A pointer to that address. No validity check is performed.
    """
    return OpaquePtr(unsafe_from_address=address)


@always_inline
def i64_ptr(address: Int) -> I64Ptr:
    """Rebuild an `I64Ptr` from a raw address.

    Args:
        address: The address of a naturally aligned 64-bit cell.

    Returns:
        A pointer to that cell. No validity or alignment check is performed.
    """
    return I64Ptr(unsafe_from_address=address)

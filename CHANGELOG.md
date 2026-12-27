# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Releases before this file are in the commit log (each release is one commit
whose subject begins with its version).

## [Unreleased]

## [0.8.0] - 2026-12-26

### Changed

- The C functions are declared in the [`libc`](https://github.com/magmalake/libc.mojo) package instead of here. A program that declares `pthread_create`, `pthread_join`, `pthread_mutex_init` or `pthread_cond_init` itself, with an `Int` where C has a pointer, has to call `libc` too: Mojo allows one declaration of a C function in a program.

### Added

- Prebuilt packages on [Mojo Forge](https://forge.mojolang.org), as `threads`, from 0.7.6 on.

## [0.7.6] - 2026-12-24

### Fixed

- Threads get a stack of at least 8 MB. On macOS they had the system default of
  512 KB, which code built with `-O0` could overflow, crashing the program. A
  larger system default is kept.

## [0.7.5] - 2026-12-21

### Changed

- Builds with pixi-build-mojo 0.3, pinned to `0.3.*`. The package stays a
  precompiled `.mojoc` (`pkg.format = "precompiled"`); 0.3 would otherwise
  ship the sources as a noarch package and reject `pkg.extra-args`.

## [0.7.4] - 2026-12-19

### Changed

- Pins lint-mojo 0.2.4.

## [0.7.3] - 2026-12-02

### Changed

- Pins lint-mojo 0.2.3.

## [0.7.2] - 2026-11-26

### Changed

- Pins lint-mojo 0.2.2.

## [0.7.1] - 2026-11-25

### Changed

- Pins lint-mojo 0.2.1.

## [0.7.0] - 2026-11-20

### Changed

- Pins lint-mojo 0.2.0.

## [0.6.1] - 2026-10-24

### Changed
- Builds on **Mojo 1.2.0** (`stable`) and the **26.8.0.dev** (Mojo 1.3.0.dev)
  nightlies. `compat/` still has one directory: 1.2.0 and 1.3.0.dev agree on
  `Atomic[Int64]`. Package pins move to `mojo-compiler ==1.2.0`, run floor `1.2.0`.

## [0.6.0] - 2026-09-20

### Changed
- **Breaking for source consumers:** the compat directory is now plain
  `compat/`, not `compat/stable` and `compat/nightly`. A build that spells
  `-I ../threads.mojo/compat/nightly` has to become
  `-I ../threads.mojo/compat`. Consumers of the published tin are unaffected;
  the conda package is precompiled and never exposed the path.

  The split existed because `std.atomic.Atomic` took a `DType` on Mojo 1.0.0
  and takes a type everywhere since. Dropping 1.0.0 leaves the two supported
  toolchains — 1.1.0 and the 26.7 nightlies — agreeing on every spelling in
  the directory, so keeping two byte-identical files whose docstrings claim
  they differ would be worse than keeping none. The mechanism stays: one
  directory selected by the include path, `$THREADS_COMPAT` still set per
  feature, so the next divergence splits it back apart without touching a
  task, a step or a consumer's task definition beyond the path.
- Builds on **Mojo 1.1.0** (`stable`) and the **26.7.0.dev** nightlies
  (`default`). `[package.host-dependencies]` and `[package.build-dependencies]`
  pin `mojo-compiler ==1.1.0` and the run dependency floors at `1.1.0`: a
  precompiled Mojo package is stamped with the compiler that produced it and
  refused by any other, so this tin's artifact is not loadable by 1.0.0 and
  1.0.0's is not loadable here.

## [0.5.2] - 2026-09-16

### Added
- `threads.thread.pin_current_to_cpu(cpu)` pins the calling thread.
  `ThreadHandle.pin_to_cpu` pins a thread you spawned; pinning the one you
  are already on had no API, which is the more common shape in a worker pool
  where each worker picks its own core after starting rather than the spawner
  reaching in. Callers were faking it by building a `ThreadHandle` from
  `pthread_self()`.

  A free function rather than a public constructor from a raw id: such a
  handle would look joinable, and joining it means a thread joining itself.
  There is no safe handle for "me", only operations on it.

## [0.5.1] - 2026-09-08

Documentation only. No code, no signature and no build input changed — the
artifact is equivalent to 0.5.0, and there is no behavioural reason to upgrade.

### Changed
- `threads.atomic`'s module docstring now says why the module *stays* on
  `std.atomic` now that the nightly regression that first forced the move
  ([modular/modular#7094](https://github.com/modular/modular/issues/7094)) has
  been fixed upstream. The intrinsics would compile again today; the module is
  not going back to them, because `std.atomic` is the interface carrying a
  compatibility promise and `pop.*` is an implementation detail of it. Worth
  writing down, since the next reader will otherwise find a workaround whose
  stated reason no longer holds and conclude it can be reverted.

## [0.5.0] - 2026-09-08

`threads.atomic` is built on `std.atomic` instead of the `pop.*` compiler
intrinsics. The two toolchains spell the type differently — `Atomic[DType.int64]`
on Mojo 1.0.0, `Atomic[Int64]` on nightly — and that is the whole of the
difference: every call site is identical once an alias hides it. So the divergent
code is **one line per toolchain**, in `compat/stable/` and `compat/nightly/`,
picked by the `-I` path; the other 400 lines are single-sourced.

**Consumers of the published tin need no change** — it ships precompiled.
Consumers building from **source paths** must add the compat directory beside
`-I ../threads.mojo/src`; this repository sets `$THREADS_COMPAT` per feature and
its own tasks show the shape.

### Changed
- **`threads.atomic` is written on `std.atomic` instead of raw MLIR
  intrinsics.** All seven primitives — `atomic_fetch_add`,
  `atomic_load_relaxed`, `atomic_load_acquire`, `atomic_store_relaxed`,
  `atomic_store_release`, `atomic_fence_acquire`, `atomic_fence_release` —
  now go through `Atomic.fetch_add` / `.load` / `.store` and `std.atomic.fence`
  with an explicit `Ordering`. `AtomicCounter` and `AtomicFlag` are unchanged
  and no public signature moved, so **no consumer's Mojo source changes**.

  This fixes a hard build break rather than being a cleanup. Nightlies from
  `26.6.0.dev2026090105` onward reject the `__mlir_attr` spelling the old
  intrinsic calls needed (`error: invalid MLIR attribute: expected '<'`, filed
  as [modular/modular#7094](https://github.com/modular/modular/issues/7094)),
  and because `atomic.mojo` was the only file in all of magmalake touching raw
  MLIR, it alone was capping every tin downstream of it below that nightly.
  There is no raw MLIR left in this repo.

- **Consumers building from source paths need one more `-I`.** The reason the
  old code reached for intrinsics in the first place has not gone away —
  `std.atomic.Atomic` takes a `DType` on Mojo 1.0.0 and a type on nightly, and
  Mojo cannot pick a *type* from a `comptime if` at module scope. So that one
  declaration, and nothing else, now lives in a file the include path selects:

  ```sh
  mojo build … -I ../threads.mojo/src -I ../threads.mojo/compat/stable    # Mojo 1.0.0
  mojo build … -I ../threads.mojo/src -I ../threads.mojo/compat/nightly   # nightly
  ```

  Each of `compat/stable/threads_compat.mojo` and
  `compat/nightly/threads_compat.mojo` is a docstring plus one
  `comptime Cell = Atomic[…]`. Consumers taking the **published tin** need no
  change at all — the conda package is precompiled here, against the stable
  spelling, via the build backend's `extra-args`.

  Expect `compat/` to grow: 1.0 and nightly are diverging rather than
  converging, and `async` is the next thing this tin will want that they spell
  differently.

- **The nightly CI leg is floored at `26.6.0.dev2026090705`**, the first
  nightly this repo pins that the old code could not compile on. A lower floor
  would let the leg pass on a toolchain that never had the problem, which would
  make the fix untestable.

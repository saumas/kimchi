"""Unit tests for host-side extension resolution (`workflow_extension.py`).

`workflow_agent_test.py` covers `WorkflowAgent`'s use of the
`extension_resolver` seam (always injected there, so it never reaches this
module's real logic). This file exercises `resolve_extension_spec` itself —
the caching, provenance and dispatch logic — through its own injectable
`npm_pack`/`npm_install_runtime_deps` seams, so it never shells out to `npm`
or touches the network either — resolution is designed to stay an
injectable seam throughout.
"""

import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path

from kimchi_agent.workflow_extension import (
    DirExtensionSpec,
    NpmExtensionSpec,
    NpmPackResult,
    resolve_extension_spec,
)


def _write_fake_npm_tarball(dest_dir: Path, filename: str, *, extra_files: dict[str, str] | None = None) -> None:
    """Build a real gzipped tar matching what `npm pack` produces: a
    top-level `package/` directory containing `package.json`. Real tarfile
    extraction logic runs against this fixture — only the network/subprocess
    call that would normally produce it is faked.
    """

    def _add_text(tar: tarfile.TarFile, arcname: str, content: str) -> None:
        data = content.encode()
        info = tarfile.TarInfo(name=arcname)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    with tarfile.open(dest_dir / filename, "w:gz") as tar:
        _add_text(tar, "package/package.json", json.dumps({"name": "fake-pkg"}))
        for rel, content in (extra_files or {}).items():
            _add_text(tar, f"package/{rel}", content)


def _fake_npm_pack(
    *,
    version: str,
    shasum: str | None = "deadbeefcafebabedeadbeefcafebabedeadbeef",
    integrity: str | None = "sha512-abc123def456ghi789==",
    calls: list[str],
) -> Callable[[str, Path], NpmPackResult]:
    def fake(pack_spec: str, dest_dir: Path) -> NpmPackResult:
        calls.append(pack_spec)
        filename = "pkg.tgz"
        _write_fake_npm_tarball(dest_dir, filename)
        return NpmPackResult(version=version, filename=filename, shasum=shasum, integrity=integrity)

    return fake


def _fake_npm_install(calls: list[Path]) -> Callable[[Path], None]:
    def fake(package_dir: Path) -> None:
        calls.append(package_dir)
        # A real `npm install --omit=dev --omit=peer` would populate this;
        # nothing reads it back in these tests, but it makes the fixture
        # honest about what the real seam leaves behind.
        (package_dir / "node_modules" / "jiti").mkdir(parents=True, exist_ok=True)

    return fake


# --- dispatch: resolve_extension_spec routes by spec type -------------------


def test_resolve_extension_spec_dispatches_dir_without_touching_npm_seams(tmp_path: Path) -> None:
    checkout = tmp_path / "kimchi-workflows"
    checkout.mkdir()

    def pack_must_not_be_called(pack_spec: str, dest_dir: Path) -> NpmPackResult:
        raise AssertionError("npm_pack must not be called for a dir: spec")

    resolved = resolve_extension_spec(
        DirExtensionSpec(path=checkout),
        cache_root=tmp_path / "cache",
        npm_pack=pack_must_not_be_called,
        npm_install_runtime_deps=lambda p: (_ for _ in ()).throw(AssertionError("must not be called")),
    )

    assert resolved.host_dir == checkout
    assert resolved.identity == f"dir:{checkout}@dirty"


# --- npm: resolution — pinned spec, cache reuse ------------------------------


def test_resolve_npm_pinned_spec_installs_once_and_uploads_from_the_extracted_package_root(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows@0.1.0")
    pack_calls: list[str] = []
    install_calls: list[Path] = []

    resolved = resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="0.1.0", calls=pack_calls),
        npm_install_runtime_deps=_fake_npm_install(install_calls),
    )

    assert pack_calls == ["@kimchi-dev/kimchi-workflows@0.1.0"]
    assert len(install_calls) == 1
    # npm_install_runtime_deps runs against the STAGING copy, before it's
    # atomically renamed into place as the cache entry — so it's the same
    # "package" leaf, under a different (pre-rename) parent.
    assert install_calls[0].name == "package"
    assert install_calls[0].parent.parent == cache_root
    assert (resolved.host_dir / "package.json").is_file()
    assert (resolved.host_dir / "node_modules" / "jiti").is_dir()
    # Uploaded verbatim by WorkflowAgent.install() — the dir has to actually
    # be the extracted package root, not the cache entry's parent.
    assert resolved.host_dir.name == "package"


def test_resolve_npm_pinned_spec_second_resolve_is_a_pure_cache_hit(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows@0.1.0")

    first_pack_calls: list[str] = []
    first_install_calls: list[Path] = []
    first = resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="0.1.0", calls=first_pack_calls),
        npm_install_runtime_deps=_fake_npm_install(first_install_calls),
    )

    # Fresh call-recording lists for the second resolve: if either seam gets
    # invoked at all, these stay non-empty and the assertion below fails —
    # that's the whole point of a cache "reuse", not just "cheaper reuse".
    second_pack_calls: list[str] = []
    second_install_calls: list[Path] = []
    second = resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="0.1.0", calls=second_pack_calls),
        npm_install_runtime_deps=_fake_npm_install(second_install_calls),
    )

    assert second_pack_calls == []
    assert second_install_calls == []
    assert second == first


def test_resolve_npm_unpinned_spec_still_calls_pack_but_reuses_install_once_version_is_known(
    tmp_path: Path,
) -> None:
    # An unpinned spec's cache directory isn't knowable without asking the
    # registry, so `npm_pack` runs every resolve (documented cost of staying
    # unpinned) — but once the resolved version is known, a second
    # resolve that lands on the SAME version must not redo the install.
    cache_root = tmp_path / "cache"
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows")  # no @<version>

    first_pack_calls: list[str] = []
    first_install_calls: list[Path] = []
    first = resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="0.9.0", calls=first_pack_calls),
        npm_install_runtime_deps=_fake_npm_install(first_install_calls),
    )
    assert first_pack_calls == ["@kimchi-dev/kimchi-workflows"]
    assert len(first_install_calls) == 1

    second_pack_calls: list[str] = []
    second_install_calls: list[Path] = []
    second = resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="0.9.0", calls=second_pack_calls),  # registry resolves the same version again
        npm_install_runtime_deps=_fake_npm_install(second_install_calls),
    )

    assert second_pack_calls == ["@kimchi-dev/kimchi-workflows"]  # pack DOES run again
    assert second_install_calls == []  # install does NOT — the version was already cached
    assert second == first


# --- cache key sanitisation ---------------------------------------------------


def test_resolve_npm_cache_dir_sanitises_a_scoped_package_name(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows@0.0.1-0")

    resolved = resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="0.0.1-0", calls=[]),
        npm_install_runtime_deps=_fake_npm_install([]),
    )

    expected = cache_root / "kimchi-dev-kimchi-workflows-0.0.1-0" / "package"
    assert resolved.host_dir == expected


def test_resolve_npm_cache_dir_for_unscoped_package_has_no_leading_dash(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    spec = NpmExtensionSpec(raw="npm:kimchi-workflows@1.2.3")

    resolved = resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="1.2.3", calls=[]),
        npm_install_runtime_deps=_fake_npm_install([]),
    )

    assert resolved.host_dir == cache_root / "kimchi-workflows-1.2.3" / "package"


# --- provenance ----------------------------------------------------------------


def test_resolve_npm_identity_includes_resolved_version_and_integrity(tmp_path: Path) -> None:
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows@0.1.0")

    resolved = resolve_extension_spec(
        spec,
        cache_root=tmp_path / "cache",
        npm_pack=_fake_npm_pack(version="0.1.0", integrity="sha512-abc123def456ghi789==", calls=[]),
        npm_install_runtime_deps=_fake_npm_install([]),
    )

    assert resolved.identity == "npm:@kimchi-dev/kimchi-workflows@0.1.0+sha512-abc123def456ghi789=="
    # short_identity carries a truncated digest — compact enough to embed in
    # AgentInfo.version, unlike the ~88-char full SRI hash in `identity`.
    assert resolved.short_identity == "npm:@kimchi-dev/kimchi-workflows@0.1.0+abc123def456"
    assert len(resolved.short_identity) < len(resolved.identity)


def test_resolve_npm_identity_falls_back_to_shasum_when_no_integrity(tmp_path: Path) -> None:
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows@0.1.0")

    resolved = resolve_extension_spec(
        spec,
        cache_root=tmp_path / "cache",
        npm_pack=_fake_npm_pack(version="0.1.0", integrity=None, shasum="deadbeefcafebabe", calls=[]),
        npm_install_runtime_deps=_fake_npm_install([]),
    )

    assert resolved.identity == "npm:@kimchi-dev/kimchi-workflows@0.1.0+sha1-deadbeefcafebabe"


def test_resolve_npm_identity_falls_back_to_the_pinned_spec_string_with_no_registry_hash(tmp_path: Path) -> None:
    # "prefer the resolved version plus the registry integrity/shasum ... ,
    # falling back to the pinned spec string" — this is that fallback: the
    # registry gave nothing to hash, so the honest identity is just the
    # resolved package@version, same shape as the original spec string.
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows@0.1.0")

    resolved = resolve_extension_spec(
        spec,
        cache_root=tmp_path / "cache",
        npm_pack=_fake_npm_pack(version="0.1.0", integrity=None, shasum=None, calls=[]),
        npm_install_runtime_deps=_fake_npm_install([]),
    )

    assert resolved.identity == "npm:@kimchi-dev/kimchi-workflows@0.1.0"
    assert resolved.short_identity == "npm:@kimchi-dev/kimchi-workflows@0.1.0"


# --- marker-file completeness: an interrupted resolve is not a cache hit ----


def test_resolve_npm_treats_a_marker_less_directory_as_a_cache_miss(tmp_path: Path) -> None:
    # Simulate a resolve that died after extraction but before the
    # `.install-complete.json` marker was written (e.g. `npm install` was
    # killed partway) — a real, plausible interrupted state, not a
    # hypothetical one. The next resolve must not trust it.
    cache_root = tmp_path / "cache"
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows@0.1.0")
    stale_package_root = cache_root / "kimchi-dev-kimchi-workflows-0.1.0" / "package"
    stale_package_root.mkdir(parents=True)
    (stale_package_root / "package.json").write_text("{}")
    # Deliberately NO .install-complete.json marker written.

    pack_calls: list[str] = []
    install_calls: list[Path] = []
    resolved = resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="0.1.0", calls=pack_calls),
        npm_install_runtime_deps=_fake_npm_install(install_calls),
    )

    # Re-resolved from scratch rather than trusting the marker-less directory.
    assert pack_calls == ["@kimchi-dev/kimchi-workflows@0.1.0"]
    assert len(install_calls) == 1
    assert (resolved.host_dir / "node_modules" / "jiti").is_dir()


def test_resolve_npm_treats_an_unparseable_marker_as_a_cache_miss(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows@0.1.0")
    entry_dir = cache_root / "kimchi-dev-kimchi-workflows-0.1.0"
    package_root = entry_dir / "package"
    package_root.mkdir(parents=True)
    (package_root / "package.json").write_text("{}")
    (entry_dir / ".install-complete.json").write_text("not valid json")

    pack_calls: list[str] = []
    resolved = resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="0.1.0", calls=pack_calls),
        npm_install_runtime_deps=_fake_npm_install([]),
    )

    assert pack_calls == ["@kimchi-dev/kimchi-workflows@0.1.0"]
    assert resolved.identity.startswith("npm:@kimchi-dev/kimchi-workflows@0.1.0+")


def test_resolve_npm_writes_marker_only_after_a_complete_install(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    spec = NpmExtensionSpec(raw="npm:@kimchi-dev/kimchi-workflows@0.1.0")

    resolve_extension_spec(
        spec,
        cache_root=cache_root,
        npm_pack=_fake_npm_pack(version="0.1.0", calls=[]),
        npm_install_runtime_deps=_fake_npm_install([]),
    )

    marker = cache_root / "kimchi-dev-kimchi-workflows-0.1.0" / ".install-complete.json"
    assert marker.is_file()
    meta = json.loads(marker.read_text())
    assert meta["identity"].startswith("npm:@kimchi-dev/kimchi-workflows@0.1.0")

    # No leftover staging directories: the successful run's temp build dir
    # was renamed into place, not left behind under the cache root.
    leftovers = [p for p in cache_root.iterdir() if p.name.startswith(".kimchi-npm-stage-")]
    assert leftovers == []

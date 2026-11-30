import ast
import sys

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

BACKEND_DIR = ROOT_DIR / "backend"

sys.path.insert(0, str(BACKEND_DIR))


LEGACY_MODULES = {"rag", "database", "ingestion", "retrieval", "database_rag", "legacy"}


def is_legacy_import(module_name):

    if not module_name:
        return False

    root_name = module_name.split(".")[0]

    return root_name in LEGACY_MODULES


def test_static_independence():

    print("\n1. Static legacy import audit")

    violations = []

    inspected_files = 0

    source_directories = [BACKEND_DIR / "app", BACKEND_DIR / "alembic"]

    for directory in source_directories:
        for path in sorted(directory.rglob("*.py")):
            inspected_files += 1

            source = path.read_text(encoding="utf-8")

            tree = ast.parse(source)

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if is_legacy_import(alias.name):
                            violations.append((str(path), node.lineno, alias.name))

                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and is_legacy_import(node.module):
                        violations.append((str(path), node.lineno, node.module))

    print("Python files inspected:", inspected_files)

    print("Legacy import violations:", len(violations))

    for violation in violations:
        print(violation)

    assert not violations

    print("Static independence: PASSED")


def test_runtime_independence():

    print("\n2. Runtime legacy independence")

    import app.cli

    from app.services.rag_service import RAGService
    from app.services.ingestion_service import IngestionService

    loaded = sorted(name for name in sys.modules if is_legacy_import(name))

    print("Loaded legacy modules:", loaded)

    assert not loaded

    print("Runtime independence: PASSED")


def test_legacy_package_exists():

    print("\n3. Historical reference preservation")

    expected_files = [
        "__init__.py",
        "database.py",
        "database_rag.py",
        "ingestion.py",
        "rag.py",
        "retrieval.py",
        "schema.sql",
    ]

    legacy_directory = BACKEND_DIR / "legacy"

    for filename in expected_files:
        path = legacy_directory / filename

        assert path.is_file(), f"Historical file missing: {path}"

        print(filename, ": FOUND")

    for filename in expected_files:
        if filename == "__init__.py":
            continue

        assert not (BACKEND_DIR / filename).exists(), (
            f"Obsolete flat file still exists: {filename}"
        )

    print("Obsolete flat implementation files: 0")

    print("Historical reference preservation: PASSED")


def main():

    test_static_independence()

    test_runtime_independence()

    test_legacy_package_exists()

    print("\n" + "=" * 60)

    print("ALL LEGACY INDEPENDENCE TESTS PASSED")


if __name__ == "__main__":
    main()

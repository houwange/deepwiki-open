"""Unit tests for api/data_pipeline.py — token counting, file filtering, repo name extraction, file content helpers."""

import os
import sys
import tempfile
from unittest.mock import patch, MagicMock, Mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from api.data_pipeline import count_tokens, DatabaseManager


# ---------------------------------------------------------------------------
# count_tokens
# ---------------------------------------------------------------------------
class TestCountTokens:
    """Tests for the count_tokens utility."""

    def test_returns_positive_int_for_normal_text(self):
        result = count_tokens("Hello, world!")
        assert isinstance(result, int)
        assert result > 0

    def test_empty_string_returns_zero(self):
        assert count_tokens("") == 0

    def test_long_text_returns_more_tokens(self):
        short = count_tokens("hi")
        long = count_tokens("This is a much longer sentence with many words in it.")
        assert long > short

    def test_ollama_embedder_type(self):
        result = count_tokens("test text", embedder_type="ollama")
        assert isinstance(result, int)
        assert result > 0

    def test_google_embedder_type(self):
        result = count_tokens("test text", embedder_type="google")
        assert isinstance(result, int)
        assert result > 0

    def test_bedrock_embedder_type(self):
        result = count_tokens("test text", embedder_type="bedrock")
        assert isinstance(result, int)
        assert result > 0

    def test_openai_embedder_type(self):
        result = count_tokens("test text", embedder_type="openai")
        assert isinstance(result, int)
        assert result > 0

    def test_backward_compat_is_ollama_flag(self):
        result = count_tokens("test", is_ollama_embedder=True)
        assert isinstance(result, int)
        assert result > 0

    def test_fallback_on_encoding_error(self):
        with patch("api.data_pipeline.tiktoken") as mock_tiktoken:
            mock_tiktoken.get_encoding.side_effect = Exception("encoding error")
            mock_tiktoken.encoding_for_model.side_effect = Exception("encoding error")
            result = count_tokens("four characters per token roughly")
            assert isinstance(result, int)
            assert result > 0


# ---------------------------------------------------------------------------
# DatabaseManager._extract_repo_name_from_url
# ---------------------------------------------------------------------------
class TestExtractRepoNameFromUrl:
    """Tests for repository name extraction."""

    def setup_method(self):
        self.db = DatabaseManager()

    def test_github_standard(self):
        assert self.db._extract_repo_name_from_url("https://github.com/owner/repo", "github") == "owner_repo"

    def test_github_with_git_suffix(self):
        assert self.db._extract_repo_name_from_url("https://github.com/owner/repo.git", "github") == "owner_repo"

    def test_github_trailing_slash(self):
        assert self.db._extract_repo_name_from_url("https://github.com/owner/repo/", "github") == "owner_repo"

    def test_gitlab_standard(self):
        assert self.db._extract_repo_name_from_url("https://gitlab.com/owner/repo", "gitlab") == "owner_repo"

    def test_gitlab_subgroup(self):
        assert self.db._extract_repo_name_from_url("https://gitlab.com/group/subgroup/repo", "gitlab") == "subgroup_repo"

    def test_bitbucket_standard(self):
        assert self.db._extract_repo_name_from_url("https://bitbucket.org/owner/repo", "bitbucket") == "owner_repo"

    def test_local_path(self):
        assert self.db._extract_repo_name_from_url("/home/user/my-repo", "local") == "my-repo"

    def test_local_path_with_git_suffix(self):
        assert self.db._extract_repo_name_from_url("/var/repos/project.git", "local") == "project"

    def test_short_url_fallback(self):
        assert self.db._extract_repo_name_from_url("https://github.com/repo", "github") == "repo"

    def test_single_name(self):
        assert self.db._extract_repo_name_from_url("my-repo", "local") == "my-repo"


# ---------------------------------------------------------------------------
# DatabaseManager basic lifecycle
# ---------------------------------------------------------------------------
class TestDatabaseManagerLifecycle:
    """Tests for DatabaseManager init and reset."""

    def test_init_state(self):
        db = DatabaseManager()
        assert db.db is None
        assert db.repo_url_or_path is None
        assert db.repo_paths is None

    def test_reset_clears_state(self):
        db = DatabaseManager()
        db.db = "something"
        db.repo_url_or_path = "http://example.com"
        db.repo_paths = {"save_repo_dir": "/tmp/test"}
        db.reset_database()
        assert db.db is None
        assert db.repo_url_or_path is None
        assert db.repo_paths is None


# ---------------------------------------------------------------------------
# get_file_content dispatcher
# ---------------------------------------------------------------------------
class TestGetFileContent:
    """Tests for the get_file_content dispatcher function."""

    def test_unsupported_repo_type_raises(self):
        from api.data_pipeline import get_file_content
        with pytest.raises(ValueError):
            get_file_content("https://example.com/repo", "file.py", repo_type="unsupported")

    def test_github_type_delegates(self):
        from api.data_pipeline import get_file_content
        with patch("api.data_pipeline.get_github_file_content", return_value="content") as mock:
            result = get_file_content("https://github.com/o/r", "f.py", repo_type="github")
            mock.assert_called_once()
            assert result == "content"

    def test_gitlab_type_delegates(self):
        from api.data_pipeline import get_file_content
        with patch("api.data_pipeline.get_gitlab_file_content", return_value="content") as mock:
            result = get_file_content("https://gitlab.com/o/r", "f.py", repo_type="gitlab")
            mock.assert_called_once()
            assert result == "content"

    def test_bitbucket_type_delegates(self):
        from api.data_pipeline import get_file_content
        with patch("api.data_pipeline.get_bitbucket_file_content", return_value="content") as mock:
            result = get_file_content("https://bitbucket.org/o/r", "f.py", repo_type="bitbucket")
            mock.assert_called_once()
            assert result == "content"


# ---------------------------------------------------------------------------
# read_all_documents with a small temp directory
# ---------------------------------------------------------------------------
class TestReadAllDocuments:
    """Tests for reading documents from a directory tree."""

    def test_reads_python_file(self, tmp_path):
        from api.data_pipeline import read_all_documents
        src = tmp_path / "src"
        src.mkdir()
        py_file = src / "hello.py"
        py_file.write_text("print('hello')")

        # Use inclusion mode to bypass default exclusions (which match /tmp/)
        docs = read_all_documents(str(tmp_path), embedder_type="openai",
                                  included_dirs=["src"])
        assert len(docs) >= 1
        assert any("hello.py" in (d.meta_data.get("file_path", "") if hasattr(d, 'meta_data') else "") for d in docs)

    def test_reads_markdown_file(self, tmp_path):
        from api.data_pipeline import read_all_documents
        sub = tmp_path / "docs_src"
        sub.mkdir()
        md_file = sub / "README.md"
        md_file.write_text("# Title\nSome content.")

        docs = read_all_documents(str(tmp_path), embedder_type="openai",
                                  included_dirs=["docs_src"])
        assert len(docs) >= 1

    def test_excludes_directory(self, tmp_path):
        from api.data_pipeline import read_all_documents
        excluded = tmp_path / "node_modules"
        excluded.mkdir()
        (excluded / "index.js").write_text("module.exports = {}")
        src = tmp_path / "src"
        src.mkdir()
        (src / "main.js").write_text("console.log('hi')")

        docs = read_all_documents(str(tmp_path), embedder_type="openai",
                                  excluded_dirs=["node_modules"], excluded_files=[])
        paths = [d.meta_data.get("file_path", "") for d in docs if hasattr(d, 'meta_data')]
        assert not any("node_modules" in p for p in paths)

    def test_empty_directory_returns_empty(self, tmp_path):
        from api.data_pipeline import read_all_documents
        docs = read_all_documents(str(tmp_path), embedder_type="openai",
                                  included_dirs=["nonexistent"])
        assert docs == []

    def test_inclusion_mode(self, tmp_path):
        from api.data_pipeline import read_all_documents
        src = tmp_path / "src"
        src.mkdir()
        (src / "app.py").write_text("x = 1")
        other = tmp_path / "other"
        other.mkdir()
        (other / "util.py").write_text("y = 2")

        docs = read_all_documents(str(tmp_path), embedder_type="openai",
                                  included_dirs=["src"])
        paths = [d.meta_data.get("file_path", "") for d in docs if hasattr(d, 'meta_data')]
        assert all("src" in p for p in paths)


# ---------------------------------------------------------------------------
# get_github_file_content
# ---------------------------------------------------------------------------
class TestGetGithubFileContent:
    """Tests for GitHub file content retrieval."""

    def test_valid_response(self):
        from api.data_pipeline import get_github_file_content
        import base64

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        content_bytes = base64.b64encode(b"print('hello')").decode()
        mock_response.json.return_value = {
            "content": content_bytes,
            "encoding": "base64",
        }

        with patch("api.data_pipeline.requests.get", return_value=mock_response):
            result = get_github_file_content("https://github.com/owner/repo", "main.py")
            assert "hello" in result

    def test_invalid_url_raises(self):
        from api.data_pipeline import get_github_file_content
        with pytest.raises(ValueError):
            get_github_file_content("not-a-url", "file.py")

    def test_github_enterprise_url(self):
        from api.data_pipeline import get_github_file_content
        import base64

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        content_bytes = base64.b64encode(b"code").decode()
        mock_response.json.return_value = {
            "content": content_bytes,
            "encoding": "base64",
        }

        with patch("api.data_pipeline.requests.get", return_value=mock_response):
            result = get_github_file_content("https://github.company.com/owner/repo", "src/app.py")
            assert result == "code"

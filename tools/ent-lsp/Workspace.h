// The identity of a workspace symbol includes the defining module and,
// for a field, its record. Offsets and editor ranges are revision-specific.
struct Target {
  std::string file, owner, member;
  StringRef name() const { return member.empty() ? owner : member; }
  bool operator==(const Target &t) const {
    return file == t.file && owner == t.owner && member == t.member;
  }
};

struct Entry {
  Target target;
  std::string keyword;
  size_t offset;
};

class Workspace {
  struct Source {
    Document doc;
    std::vector<Entry> entries;
    std::set<std::string> imports;
    bool analyzed = false;
    std::optional<llvm::sys::TimePoint<>> stamp;
    void scan(StringRef path);
    std::optional<Target> identify(StringRef path, Token token, Token prev,
                                   Token next) const;
  };
  ProjectFiles &files;
  llvm::StringMap<Document> &documents;
  const std::vector<std::string> &directories;
  std::map<std::string, Source> sources;
  Overlay overlay;
  std::string active;
  lsp::URIForFile current;
  void refresh();
  Source &semantic(const std::string &path);
  std::set<std::string> dependents(const Target &target) const;
  lsp::URIForFile uri(const std::string &path) const;
  using Uses = std::map<std::string, std::vector<size_t>>;
  Uses occurrences(const Target &, bool include);

public:
  Workspace(ProjectFiles &files, llvm::StringMap<Document> &documents,
            const std::vector<std::string> &directories)
      : files(files), documents(documents), directories(directories) {}
  std::optional<Target> select(const lsp::URIForFile &, size_t);
  bool editable(const Target &) const;
  std::string rename(const Target &, StringRef, lsp::WorkspaceEdit &);
  std::vector<lsp::Location> references(const Target &, bool include);
  llvm::json::Array symbols(StringRef query);
  std::string usage(const Target &,
                    std::vector<lsp::Location> *jumps = nullptr);
};

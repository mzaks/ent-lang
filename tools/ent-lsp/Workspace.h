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

/// Runs the front end over files of the workspace on threads of its own. It
/// is given copies, so that the server goes on with its documents meanwhile;
/// what it found waits to be taken.
class Indexer {
public:
  struct Files {
    std::map<std::string, std::string> texts;
    Overlay overlay;
  };
  struct Job {
    std::string path, text;
    uint64_t revision;
    std::shared_ptr<const Files> files;
  };
  struct Result {
    std::string path;
    uint64_t revision;
    Analysis analysis;
    completion::Locals locals;
  };
  Indexer(ProjectFiles &files, const std::vector<std::string> &directories)
      : files(files), directories(directories) {}
  ~Indexer();
  /// Do `jobs` next, and of those waiting `keep(job)` says which still
  /// matter and `first(job)` which come before the others.
  void add(std::vector<Job> jobs, llvm::function_ref<bool(const Job &)> keep,
           llvm::function_ref<bool(const Job &)> first);
  /// What is done since the last time. Waits for something until `end`, if
  /// there is one.
  std::vector<Result>
  take(std::optional<std::chrono::steady_clock::time_point> end);

private:
  void work();
  ProjectFiles &files;
  const std::vector<std::string> &directories;
  std::mutex mutex;
  std::condition_variable waiting, done;
  std::deque<Job> jobs;
  std::vector<Result> results;
  std::vector<std::thread> threads;
  unsigned running = 0;
  bool stopping = false;
};

class Workspace {
  struct Source {
    Document doc;
    std::vector<Entry> entries;
    std::set<std::string> imports;
    bool analyzed = false, queued = false;
    uint64_t revision = 0;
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
  /// Modules that are read but are outside the workspace, and when they
  /// were last written.
  std::map<std::string, llvm::sys::TimePoint<>> outside;
  uint64_t revisions = 0;
  Indexer indexer;
  void refresh();
  void accept(Indexer::Result result);
  /// Have `paths` analyzed: all of them, or what `budget` allows; the rest
  /// goes on in the background.
  void index(const std::set<std::string> &paths,
             std::optional<std::chrono::milliseconds> budget = {});
  Source &semantic(const std::string &path);
  std::set<std::string> dependents(const Target &target) const;
  lsp::URIForFile uri(const std::string &path) const;
  using Uses = std::map<std::string, std::vector<size_t>>;
  /// Of the files that are analyzed.
  Uses occurrences(const Target &, bool include);

public:
  Workspace(ProjectFiles &files, llvm::StringMap<Document> &documents,
            const std::vector<std::string> &directories)
      : files(files), documents(documents), directories(directories),
        indexer(files, directories) {}
  bool patient = false;
  std::optional<Target> select(const lsp::URIForFile &, size_t);
  bool editable(const Target &) const;
  std::string rename(const Target &, StringRef, lsp::WorkspaceEdit &);
  std::vector<lsp::Location> references(const Target &, bool include);
  llvm::json::Array symbols(StringRef query);
  std::string usage(const Target &,
                    std::vector<lsp::Location> *jumps = nullptr,
                    size_t *left = nullptr, size_t *all = nullptr);
};

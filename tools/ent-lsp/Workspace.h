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
  /// Whether the files a rename changes, and those that import them, would
  /// still be read without errors.
  struct Check {
    std::string key;
    std::atomic<size_t> left{0};
    /// The first of those that would not, by their paths.
    std::string broken;
  };
  struct Files {
    std::map<std::string, std::string> texts;
    Overlay overlay;
  };
  struct Job {
    std::string path, text;
    uint64_t revision;
    std::shared_ptr<const Files> files;
    /// Of a check; not needed any more once that is gone.
    bool checks = false;
    std::weak_ptr<Check> check = {};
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
  /// Waits until more is done than when it was last `seen`; false where
  /// nothing more comes.
  bool more(uint64_t &seen);
  /// Let the threads end after what they are at.
  void quit();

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
  uint64_t finished = 0;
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
  std::vector<std::shared_ptr<Indexer::Check>> checks;
  void add(std::vector<Indexer::Job> jobs,
           const std::set<std::string> &paths = {});
  lsp::URIForFile uri(const std::string &path) const;
  using Uses = std::map<std::string, std::vector<size_t>>;
  /// Of the files that are analyzed.
  Uses occurrences(const Target &, bool include);

public:
  Workspace(ProjectFiles &files, llvm::StringMap<Document> &documents,
            const std::vector<std::string> &directories)
      : files(files), documents(documents), directories(directories),
        indexer(files, directories) {}
  /// Wait for what is not there yet, rather than say so (for tests).
  bool patient = false;

  // What needs more than is known has it done in the background and says
  // that it is not there yet (false, or nothing). `ready` then tells when
  // to ask again from the start: files may have changed in between.
  std::function<bool()> ready;
  /// Look at the files as they are now, and at `file` with the compiler:
  /// before `select`.
  bool prepare(const lsp::URIForFile &file);
  bool have(const std::set<std::string> &paths);
  /// Why not, or an empty text and the edit.
  std::optional<std::string> rename(const Target &, StringRef,
                                    lsp::WorkspaceEdit &);

  std::optional<Target> select(size_t);
  bool editable(const Target &) const;
  /// The files that may use a target, and those that may name it.
  std::set<std::string> dependents(const Target &target) const;
  std::set<std::string> mentions(const Target &target) const;
  std::vector<lsp::Location> references(const Target &, bool include);
  llvm::json::Array symbols(StringRef query);
  std::string usage(const Target &,
                    std::vector<lsp::Location> *jumps = nullptr,
                    size_t *left = nullptr, size_t *all = nullptr);
  /// Take what was done in the background.
  void collect();
  /// Nobody waits for a rename any more.
  void dropChecks() { checks.clear(); }
  bool more(uint64_t &seen) { return indexer.more(seen); }
  void quit() { indexer.quit(); }
};

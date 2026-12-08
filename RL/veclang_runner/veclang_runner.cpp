#include "fheco/fheco.hpp"
#include "fheco/code_gen/program_export.hpp"
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <sys/wait.h>
#include <unistd.h>
#include "./global_variables.hpp"

using namespace std;
using namespace fheco;

namespace
{
bool env_flag(const char *name)
{
  const char *v = getenv(name);
  return v && string(v) == "1";
}

// VECLANG_TIMING=1 prints the time of each stage to stderr.
struct Laps
{
  bool on = env_flag("VECLANG_TIMING");
  chrono::steady_clock::time_point last = chrono::steady_clock::now();

  void operator()(const char *stage)
  {
    if (!on)
      return;
    auto now = chrono::steady_clock::now();
    cerr << "[veclang_timing] " << stage << " " << chrono::duration<double, milli>(now - last).count() << " ms"
         << endl;
    last = now;
  }
};

// Compiles the program described by ../vectorized_code.txt, ../inputs.txt and ./fhe_io_example.txt
// (relative to the current directory). With export_only, the generated code is discarded instead of
// written to generated_fhe.go / .cu (the program export is recorded while the code is generated, so
// generation itself still runs) and the statistics pass is skipped: the memory estimator needs only
// the export.
void compile_one(int backend, bool export_only, Laps &lap)
{
  if (!export_only)
  {
    // Diagnostic: check input files exist and have content
    auto check_file = [](const string &path) {
      ifstream f(path);
      if (!f.is_open())
      {
        cerr << "[veclang_runner] MISSING: " << path << endl;
        return;
      }
      f.seekg(0, ios::end);
      auto sz = f.tellg();
      cerr << "[veclang_runner] " << path << " size=" << sz << " bytes" << endl;
    };
    check_file("../vectorized_code.txt");
    check_file("../inputs.txt");
    check_file("fhe_io_example.txt");
  }

  string func_name = "fhe";
  const auto &func = Compiler::create_func(func_name, 1, 20, false, true);
  cerr << "[veclang_runner] create_func done" << endl;
  lap("create_func");
  Compiler::format_vectorized_code(func, false);
  cerr << "[veclang_runner] format_vectorized_code done, terms=" << func->get_top_sorted_terms().size() << endl;
  lap("format_vectorized_code");

  if (backend == 1)
  {
    cerr << "[veclang_runner] generating Lattigo code..." << endl;
    if (export_only)
    {
      ostream null_os(nullptr); // discards everything written to it
      Compiler::gen_lattigo_code(func, null_os, numeric_limits<size_t>::max(), true);
    }
    else
    {
      ofstream go_os("generated_fhe.go");
      if (!go_os)
        throw logic_error("failed to create Go output file");
      Compiler::gen_lattigo_code(func, go_os, numeric_limits<size_t>::max(), true);
      go_os.close();
    }
    lap("gen_lattigo_code");
    cout << "lattigo_output: generated_fhe.go" << endl;
  }
  else if (backend == 2)
  {
    cerr << "[veclang_runner] generating HEonGPU code..." << endl;
    if (export_only)
    {
      ostream null_os(nullptr);
      Compiler::gen_heongpu_code(func, null_os, 1);
    }
    else
    {
      ofstream cu_os("generated_fhe.cu");
      if (!cu_os)
        throw logic_error("failed to create CUDA output file");
      Compiler::gen_heongpu_code(func, cu_os, 1);
      cu_os.close();
    }
    lap("gen_heongpu_code");
    cout << "heongpu_output: generated_fhe.cu" << endl;
  }
  else
  {
    string gen_name = "_gen_he_" + func_name;
    string gen_path = "he/" + gen_name;

    ofstream header_os(gen_path + ".hpp");
    if (!header_os)
      throw logic_error("failed to create header file");

    ofstream source_os(gen_path + ".cpp");
    if (!source_os)
      throw logic_error("failed to create source file");

    Compiler::gen_he_code(func, header_os, gen_name + ".hpp", source_os);
  }

  if (export_only)
    return;
  util::Quantifier quantifier{func};
  quantifier.run_all_analysis();
  quantifier.print_info(cout);
  lap("quantifier");
}

// --serve: compile many programs without starting a process for each (about 4.5 ms of the 8 ms a
// compilation took). Each request is one line on stdin, "<run_dir> <export_path>": the program's
// input files are <run_dir>/../vectorized_code.txt, <run_dir>/../inputs.txt and
// <run_dir>/fhe_io_example.txt, as for a single run started in <run_dir>. The answer is one line on
// stdout, "@@veclang ok" or "@@veclang error <message>"; the compiler's own messages also go to
// stdout, so the client reads until the line starting with "@@veclang".
//
// Each request is compiled in a forked child, which starts from an exact copy of this process before
// any compilation: the compiler keeps global state (functions, term ids, parser labels) and some of its
// outputs depend on where earlier programs left the heap, so reusing one process gives different (if
// equivalent) programs. A child gives the export a fresh process would write, by construction, and a
// crash of the compiler (abort, segfault) only ends the child.
int serve(int backend)
{
  cout << unitbuf; // the child's output must reach the pipe before it _exits
  string line;
  while (getline(cin, line))
  {
    if (line.empty())
      continue;
    istringstream req(line);
    string run_dir, export_path;
    req >> run_dir >> export_path;
    if (run_dir.empty() || export_path.empty())
    {
      cout << "@@veclang error expected \"<run_dir> <export_path>\"" << endl;
      continue;
    }
    pid_t pid = fork();
    if (pid < 0)
    {
      cout << "@@veclang error fork failed" << endl;
      continue;
    }
    if (pid == 0)
    {
      int code = 0;
      try
      {
        filesystem::current_path(run_dir);
        code_gen::ProgramExport::set_path(export_path);
        Laps lap;
        compile_one(backend, true, lap);
      }
      catch (const exception &e)
      {
        cerr << "[veclang_runner] " << e.what() << endl;
        code = 2;
      }
      cout.flush();
      _exit(code); // no destructors or atexit handlers: they belong to the parent
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0)
      cout << "@@veclang ok" << endl;
    else if (WIFSIGNALED(status))
      cout << "@@veclang error compiler killed by signal " << WTERMSIG(status) << endl;
    else
      cout << "@@veclang error compiler exited with " << WEXITSTATUS(status) << endl;
  }
  return 0;
}
} // namespace

int main(int argc, char **argv)
{
  // veclang_runner --serve <cse> <const_folding> <backend>: see serve().
  bool serve_mode = argc > 1 && string(argv[1]) == "--serve";
  if (serve_mode)
  {
    --argc;
    ++argv;
  }

  bool cse = true;
  if (argc > 1) cse = stoi(argv[1]);
  if (cse)
  {
    Compiler::enable_cse();
    Compiler::enable_order_operands();
  }
  else
  {
    Compiler::disable_cse();
    Compiler::disable_order_operands();
  }

  bool const_folding = true;
  if (argc > 2) const_folding = stoi(argv[2]);
  if (const_folding)
    Compiler::enable_const_folding();
  else
    Compiler::disable_const_folding();

  // argv[3]: backend selection — 0 = SEAL (default), 1 = Lattigo/CKKS, 2 = HEonGPU/CKKS
  int backend = 0;
  if (argc > 3) backend = stoi(argv[3]);

  if (serve_mode)
    return serve(backend);

  // argv[4]: optional path where the Lattigo or HEonGPU generator also writes the program it emits (JSON,
  // one entry per term), for the peak-memory analysis (RL/fhe_rl/program_memory.py)
  if (argc > 4) fheco::code_gen::ProgramExport::set_path(argv[4]);

  // VECLANG_EXPORT_ONLY=1: see compile_one.
  Laps lap;
  compile_one(backend, env_flag("VECLANG_EXPORT_ONLY"), lap);
  return 0;
}

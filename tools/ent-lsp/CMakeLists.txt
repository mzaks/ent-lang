add_llvm_executable(ent-lsp ent-lsp.cpp)
target_include_directories(ent-lsp PRIVATE ${PROJECT_SOURCE_DIR}/lib/Ent/Import)
llvm_update_compile_flags(ent-lsp)
target_link_libraries(ent-lsp PRIVATE
  MLIREnt
  MLIREntImport
  MLIREntTransforms
  MLIRArithDialect
  MLIRFuncDialect
  MLIRSCFDialect
  MLIRPass
  LLVMSupportLSP
)
mlir_check_all_link_libraries(ent-lsp)

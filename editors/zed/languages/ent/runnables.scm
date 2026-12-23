((test "test" @run name: (string) @ent_test)
  (#set! tag ent-test))

((property "property" @run name: (string) @ent_test)
  (#set! tag ent-property))

((main "main" @run)
  (#set! tag ent-main))

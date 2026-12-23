# Fast tier: finishes in seconds and needs no idle machine.
foreach t : ['report', 'thread']
  test(t, executable('test_' + t, 'test_' + t + '.c',
    include_directories: inc_src,
    c_args: strict_args,
    link_with: core_lib,
    dependencies: threads,
  ), suite: 'fast')
endforeach

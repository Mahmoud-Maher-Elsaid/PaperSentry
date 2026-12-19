def pytest_configure(config):
    config.addinivalue_line("markers", "dryrun: miniature end-to-end run of every run_final stage (slow, GPU)")

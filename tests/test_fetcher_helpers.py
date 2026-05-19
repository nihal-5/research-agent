from research_agent.pipeline.fetcher import _looks_like_js_shell, _to_id_wayback, _visible_text


SUBSTANTIVE_HTML = """\
<!doctype html><html><head><title>Postgres 17 release notes</title></head>
<body>
  <article>
    <h1>Postgres 17 release notes</h1>
    <p>PostgreSQL 17 adds incremental backups via pg_basebackup, letting you
       capture only the pages changed since the last full backup. This
       dramatically reduces backup size for large clusters that change slowly,
       and pairs well with the existing point-in-time recovery workflow.</p>
    <p>The release also includes major performance improvements to vacuum,
       including a new memory management subsystem that scales to very large
       relations without consuming gigabytes of maintenance work memory. The
       practical effect is faster index cleanup and lower I/O during autovacuum
       on busy systems.</p>
    <p>Logical replication picks up failover slots and a new pg_createsubscriber
       tool that simplifies bootstrapping a subscriber from a physical replica.
       Together they remove most of the manual choreography that previous
       versions required for high availability setups using logical decoding.</p>
    <p>On the SQL surface, MERGE has been extended to support RETURNING with
       the new merge_action() function, WHEN NOT MATCHED BY SOURCE, and
       updatable views. SQL/JSON gains JSON_TABLE and the standard query
       functions JSON_EXISTS, JSON_QUERY, and JSON_VALUE.</p>
    <p>Partitioning gets meaningful improvements as well: identity columns
       and exclusion constraints are now permitted on partitioned tables,
       removing two longstanding workarounds and making partitioned schemas
       feel closer to first-class citizens in the DDL layer.</p>
    <p>On the operations side, pg_upgrade now preserves logical replication
       slots and subscription state across major-version upgrades, and
       sslnegotiation=direct shaves a round-trip off the initial TLS handshake
       when connecting clients to the server.</p>
  </article>
</body></html>
"""


SPA_SHELL_HTML = """\
<!doctype html><html><head><title>App</title></head>
<body>
  <div id="root"></div>
  <script src="/static/js/main.abc123.js"></script>
  <script src="/static/js/runtime.def456.js"></script>
  <script src="/static/js/vendor.ghi789.js"></script>
  <noscript>You need to enable JavaScript to run this app.</noscript>
</body></html>
""" + ("<script>var x=1;</script>" * 200)


def test_visible_text_strips_scripts():
    text = _visible_text(SUBSTANTIVE_HTML)
    assert "PostgreSQL 17" in text
    assert "var" not in text


def test_substantive_page_passes():
    assert _looks_like_js_shell(SUBSTANTIVE_HTML) is False


def test_spa_shell_flagged():
    assert _looks_like_js_shell(SPA_SHELL_HTML) is True


def test_to_id_wayback_inserts_id_modifier():
    snap = "https://web.archive.org/web/20240101120000/https://example.com/x"
    out = _to_id_wayback(snap)
    assert out == "https://web.archive.org/web/20240101120000id_/https://example.com/x"


def test_to_id_wayback_idempotent():
    snap = "https://web.archive.org/web/20240101120000id_/https://example.com/x"
    assert _to_id_wayback(snap) == snap

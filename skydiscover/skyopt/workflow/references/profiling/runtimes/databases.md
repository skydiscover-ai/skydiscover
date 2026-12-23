---
name: databases
description: >-
  SQL profiling for PostgreSQL, MySQL, SQLite and DuckDB: plans, statement statistics, work counters
  and planner, index, memory and bulk-load levers. Read when the graded work is SQL queries, schema,
  data loading or database configuration.
---
# Database profiling

PostgreSQL 16-18, MySQL 8.4 and 9.7, SQLite 3.54, DuckDB 1.5; host CPU and disk profiling live in
hardware/cpu.md and runtimes/linux-system.md; client load and tail latency in runtimes/services.md.

## Tools and access

- Check the engine version first; tools are gated on it. PG and DuckDB `SELECT version();`, MySQL
  `SELECT VERSION();`, SQLite `SELECT sqlite_version();` (Python's `sqlite3.sqlite_version` is often
  years older than the CLI).
- PG gates: 16+ GENERIC_PLAN, pg_stat_io; 17+ SERIALIZE, MEMORY, pg_buffercache_evict(); 18+
  automatic BUFFERS, Index Searches, B-tree skip scan, async I/O.
- PG pg_stat_statements: `shared_preload_libraries = 'pg_stat_statements'`, restart,
  `CREATE EXTENSION pg_stat_statements`; compute_query_id must stay auto or on; track = 'all' adds
  statements run inside functions.
- PG auto_explain: `LOAD 'auto_explain'` (superuser), then `SET auto_explain.log_min_duration = 0;`
  and `SET auto_explain.log_analyze = true;`, in test sessions only, since it then times every
  statement; log_timing = off cuts most of that cost, and log_buffers/log_wal do nothing without
  log_analyze.
- PG track_io_timing (default off) adds I/O wait times to EXPLAIN BUFFERS, pg_stat_statements and
  pg_stat_io; run `pg_test_timing` first (good: over 90% of calls under 1 us).
- SQLite CLI: `.timer on`, `.stats on` (sqlite3_stmt_status counters, which Python's sqlite3 cannot
  read), `.scanstats on` (needs a SQLITE_ENABLE_STMT_SCANSTATUS build), `.expert` (index advice),
  `.diskused` (3.54+, space per table and index).
- DuckDB: `PRAGMA enable_profiling = 'json'; PRAGMA profiling_output = 'scratch/p.json';`
  (profiling_mode = 'detailed' adds phase timings); on 2.x confirm names with duckdb_settings().

## Capture

- PG plan: `EXPLAIN (ANALYZE, BUFFERS, SETTINGS, WAL, FORMAT JSON) <stmt>` (PG 18 adds BUFFERS by
  itself). WAL, TIMING and SERIALIZE need ANALYZE; GENERIC_PLAN excludes it.
- Without SERIALIZE TEXT or BINARY, PG skips output conversion and de-TOASTing; network time is
  never measured.
- PG EXPLAIN ANALYZE executes the statement: `BEGIN; EXPLAIN ANALYZE UPDATE ...; ROLLBACK;`.
  `EXPLAIN (ANALYZE, TIMING OFF)` keeps counts and total time without per-node timer cost.
- PG window: `SELECT pg_stat_statements_reset();` and `SELECT pg_stat_reset_shared('io');` before
  each run.
- MySQL `EXPLAIN ANALYZE <stmt>` runs it and prints a TREE of estimated vs actual rows, per-loop ms
  and loops. 8.4 allows only FORMAT=TREE; 9.7 adds FORMAT=JSON with explain_json_format_version = 2.
- MySQL counter window, one connection: `FLUSH STATUS;`, the query,
  `SHOW SESSION STATUS LIKE 'Handler_read%';`.
- MySQL digest window: `TRUNCATE TABLE performance_schema.events_statements_summary_by_digest;`
  (SUM_* and QUANTILE_95/99 columns are picoseconds).
- MySQL slow log: `SET GLOBAL slow_query_log=1, long_query_time=0, log_output='FILE';` plus
  `SET SESSION long_query_time=0;` in open connections; log_slow_extra=ON adds per-statement Read_*
  and Sort_* counts; summarize with mysqldumpslow.
- MySQL optimizer trace: `SET optimizer_trace="enabled=ON";`, run the query, then
  `SELECT * FROM INFORMATION_SCHEMA.OPTIMIZER_TRACE;` in the same session.
- SQLite: `.eqp on` or prefix EXPLAIN QUERY PLAN; sqlite3_stmt_status with resetFlg=1 zeroes
  counters.
- DuckDB `EXPLAIN ANALYZE <stmt>` shows per-operator time, estimated cardinality (EC) and actual
  cardinality; operator times sum across threads; hash joins print probe side left, build side
  right.
- DuckDB saved JSON profiles render to HTML with `python -m duckdb.query_graph scratch/p.json`.

## Commands

- PG load: `pgbench -p $PORT -n -f q.sql -M prepared -r -T 60 -c 4 -j 4 -P 5 db`.
- PG statistics: `ALTER TABLE t ALTER COLUMN c SET STATISTICS 1000;` (default 100) and
  `CREATE STATISTICS s (ndistinct | dependencies | mcv) ON a, b FROM t;`, then `ANALYZE t;`.
- PG covering index: `CREATE INDEX ON tab(x) INCLUDE (y);` (B-tree, GiST and SP-GiST only;
  expressions cannot be INCLUDE columns); for an index on f(x), INCLUDE x; VACUUM before measuring.
- PG join order: explicit JOINs with `SET join_collapse_limit = 1;` (default 8; GEQO from 12 FROM
  items).
- PG bulk load: COPY (else many INSERTs in one transaction), indexes and FKs after, higher
  maintenance_work_mem (default 64MB) and max_wal_size, ANALYZE after. With wal_level=minimal, COPY
  in the transaction that created or truncated the table writes no WAL.
- MySQL: `EXPLAIN FORMAT=TREE <stmt>` plans without running; read
  `SHOW SESSION STATUS LIKE 'Last_query_cost';` right after a query.
- MySQL hints `/*+ ... */` after the verb: JOIN_ORDER, JOIN_FIXED_ORDER, INDEX/NO_INDEX, BNL/NO_BNL
  (hash join), SKIP_SCAN, NO_ICP, MERGE/NO_MERGE, SEMIJOIN, SET_VAR(var=val).
- MySQL histogram: `ANALYZE TABLE t UPDATE HISTOGRAM ON col WITH N BUCKETS;` (1-1024, default 100).
  Trial index drop: `ALTER TABLE t ALTER INDEX i INVISIBLE;` (VISIBLE undoes).
- MySQL InnoDB bulk load: `SET autocommit=0, unique_checks=0, foreign_key_checks=0;` ... `COMMIT;`
  for clean data; LOAD DATA (about 20x faster than INSERTs) or multi-row INSERT in PRIMARY KEY
  order; `ALTER INSTANCE DISABLE INNODB REDO_LOG` only on a new, disposable instance.
- SQLite statistics: `PRAGMA optimize;` before closing (long-lived connections also
  `PRAGMA optimize=0x10002;` on open); `PRAGMA analysis_limit=1000` for a fast ANALYZE.
- SQLite writes: `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;` (no corruption, may lose the
  last commits on power loss).
- SQLite memory: `PRAGMA cache_size=-262144;` (about 256 MB; default about 2 MB),
  `PRAGMA mmap_size=N;`, `PRAGMA temp_store=MEMORY;`, `PRAGMA locking_mode=EXCLUSIVE;`.
- SQLite join order: `FROM a CROSS JOIN b` makes a the outer loop.
- DuckDB: `SET threads = 8; SET memory_limit = '16GB';` (defaults all cores, 80% of RAM);
  `SET disabled_optimizers = 'join_order,build_side_probe_side';` follows the written join order;
  `SET preserve_insertion_order = false;` cuts import memory.

## Metrics that matter

| Metric | Read it as |
|---|---|
| PG Buffers shared hit + read | the work done; includes child nodes |
| PG estimated vs actual rows | large gap = bad statistics |
| PG Rows Removed by Filter / Index Recheck | large = index or partition key not selecting |
| PG Index Searches (18) | index descents, up to one per IN value; fewer is better |
| PG WAL records, fpi, bytes | WAL volume of the statement; lower per unit of work is better for writes |
| pg_stat_statements blocks/calls, rows/calls | timer-free per-call work |
| pg_stat_io evictions; client-backend writes | raise shared_buffers (default 128MB; start ~25% of RAM, >40% rarely helps); tune checkpoints |
| MySQL Last_query_cost | optimizer cost of the last query; 0 = nothing compiled |
| MySQL Rows_examined vs rows sent | far apart = scans or poor filtering |
| MySQL Handler_read_rnd_next vs read_key, read_next | table scans vs index access |
| MySQL Select_full_join, Sort_merge_passes | add an index; raise sort_buffer_size |
| MySQL Innodb_buffer_pool_reads / _read_requests | high = buffer pool small or cold |
| MySQL EXPLAIN type ALL, Using filesort, Using temporary | first targets on big tables |
| SQLite VM_STEP | proxy for total work; undefined above 2147483647 |
| SQLite FULLSCAN_STEP, SORT, AUTOINDEX | full scan; index could remove a sort; create an index |
| DuckDB CPU_TIME vs LATENCY | LATENCY far above CPU_TIME = time in parse and plan |
| DuckDB CUMULATIVE_ROWS_SCANNED, CUMULATIVE_CARDINALITY, TOTAL_BYTES_READ | work independent of thread scheduling |
| DuckDB EC vs actual cardinality | blow-up after a join = bad join order; load Parquet into native tables |

## Symptoms and levers

| Symptom | Cause | Lever |
|---|---|---|
| Full scan, few rows kept | no usable index | index filter columns, equality first; skip scan (PG 18, MySQL, SQLite) needs a low-distinct leading column |
| Spills: temp blocks, Hash Batches > 1 | work memory too small | PG work_mem (4MB per node), hash_mem_multiplier (2.0; 2-8 once work_mem >= 40MB); MySQL sort_buffer_size, join_buffer_size, open_files_limit; DuckDB fewer threads (1-2 GB/thread for aggregation, 3-4 for joins) |
| PG Heap Fetches > 0 | not covering, stale visibility map | INCLUDE columns, VACUUM; SQLite covering index is about 2x |
| Slow DuckDB load | row-by-row INSERT above ~100k rows | scanner extension, then Parquet/CSV load, then Appender |
| SQLite a few dozen commits/s | each INSERT is a fsynced transaction | one transaction, one prepared statement (50,000+ INSERTs/s); synchronous=OFF risks corruption |
| Short PG query slow, JIT in plan | cost above jit_above_cost (100000) | `SET jit = off;` or raise jit_above_cost |
| Prepared statement slow after 5 runs | generic plan, skewed values | `SET plan_cache_mode = force_custom_plan;`; inspect `EXPLAIN (GENERIC_PLAN) ... $1` |
| PG skips indexes on fast storage | random_page_cost 4.0 vs seq_page_cost 1.0 | lower random_page_cost |
| PG CTE ignores indexes | CTE materialized | `WITH w AS NOT MATERIALIZED (...)`; MATERIALIZED only as a deliberate fence |
| SQLite LIKE 'abc%' unindexed | collation or case | BINARY with case_sensitive_like on, or NOCASE with it off |
| DuckDB uses few threads | one thread per 122,880-row row group | k threads need k*122,880 rows; Parquet row groups 100K-1M rows |
| DuckDB in-memory slow | uncompressed (TPC-H Q1: 4.22 s vs 0.55 s) | `ATTACH ':memory:' AS db (COMPRESS)` or a file |
| DuckDB slow joins or aggregations | VARCHAR keys | narrowest types (BIGINT, DATETIME) |
| DuckDB filter reads everything | zonemaps cannot prune unsorted data | sort on filter columns; ART index helps only equality/IN |
| PG 18 I/O differs from 17 | async I/O | io_method=sync (restart) to compare; io_workers 3, effective_io_concurrency 16 |
| PG scans all partitions | pruning uses partition-key filters only | filter on the key; look for 'Subplans Removed' |

## Target and yardstick

- Pick the target from a statement profile (pg_stat_statements total_exec_time, MySQL digests or
  sys.statement_analysis, DuckDB profile JSON, SQLite `.timer`), keyed by queryid or digest.
- PG: climb shared hit+read at the plan root, which barely depends on load, never the hit/read
  split. pg_buffercache_evict*() leaves the OS page cache, so cold runs are only partly cold.
- MySQL: Last_query_cost for plan A/B, Handler_* or Rows_examined for rows touched. Freeze
  statistics first: ANALYZE TABLE uses random dives and innodb_stats_auto_recalc recomputes after
  10% of rows change, so ANALYZE once, then set innodb_stats_auto_recalc=OFF.
- SQLite: VM_STEP; for small changes, `valgrind --tool=cachegrind ./bench` 'I refs' repeat to 7+
  significant digits vs about 1 for wall clock.
- DuckDB: rows-scanned and bytes-read metrics, with threads and memory_limit pinned.
- Counters and costs are proxies: confirm on the real timed grade at real data volume (pgbench -P,
  slow log Query_time, `.timer`, LATENCY).

## Pitfalls

- EXPLAIN ANALYZE adds per-row timer cost (PG docs: about 70% slower); never compare it with plain
  runs.
- PG actual time and rows are per loop; multiply by loops. PG 18 prints rows=7000.00, not integers.
- pg_stat_statements in PG 18 merges IN lists of different lengths and same-named tables across
  schemas; PG 17 renamed blk_read_time to shared_blk_read_time.
- MySQL 8.4: write FORMAT=TREE when explain_format=JSON is the session default. Read
  `@@explain_json_format_version` (1 in 8.4, 2 from 9.5) before parsing JSON plans.
- MySQL slow log excludes lock wait time and drops statements under min_examined_row_limit.
- MySQL digests truncate at max_digest_length; a full digest table folds new statements into a
  DIGEST NULL row.
- MySQL Created_tmp_disk_tables misses TempTable overflow to mmap files (temptable_use_mmap).
- MySQL invisible indexes are still maintained, so they show the read gain only.
- MySQL histograms go stale until rebuilt, and the optimizer prefers index range estimates over
  them.
- SQLite EXPLAIN QUERY PLAN layout is unstable: match keywords (SCAN, SEARCH, USING COVERING INDEX,
  USE TEMP B-TREE); the first entry is the outer loop.
- SQLite without ANALYZE assumes 10 duplicates per index value and never skip-scans.
- SQLite WAL: transactions over ~100MB favor rollback journals, WAL can fail above ~1GB, and WAL
  does not work on network filesystems.
- DuckDB PK, FK and UNIQUE constraints slow loading (PK 461.6 s, added after load 242.0 s, none
  121.0 s) and rarely speed queries.
- DuckDB needs at least 125 MB per thread, ideally 1-4 GB; list(), string_agg() and PIVOT cannot
  spill. Querying Parquet directly was 1.1-5.0x slower than native tables; musl builds can be over
  5x slower.

## Sources

- PostgreSQL EXPLAIN: https://www.postgresql.org/docs/current/using-explain.html
- PostgreSQL planner settings: https://www.postgresql.org/docs/current/runtime-config-query.html
- PostgreSQL 18 release notes: https://www.postgresql.org/docs/release/18.0/
- MySQL 8.4 EXPLAIN: https://dev.mysql.com/doc/refman/8.4/en/explain.html
- MySQL 8.4 status variables: https://dev.mysql.com/doc/refman/8.4/en/server-status-variables.html
- SQLite CLI: https://www.sqlite.org/cli.html
- SQLite PRAGMA reference: https://www.sqlite.org/pragma.html
- DuckDB profiling: https://duckdb.org/docs/current/dev/profiling.html
- DuckDB workload tuning:
  https://duckdb.org/docs/current/guides/performance/how_to_tune_workloads.html

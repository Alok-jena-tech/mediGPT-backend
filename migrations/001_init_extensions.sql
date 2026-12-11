-- 001_init_extensions.sql
-- Core PostgreSQL extensions required across MediGPT modules:
-- pgcrypto: gen_random_uuid() for UUID primary keys
-- pg_trgm: fast trigram similarity search for medicine lookup
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

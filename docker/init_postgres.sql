-- Provision dedicated database for the FastAPI A/B router (Database-per-Service)
SELECT 'CREATE DATABASE ab_router'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'ab_router')\gexec

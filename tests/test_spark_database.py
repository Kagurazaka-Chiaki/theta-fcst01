from theta_fcst.spark_database import DatabaseConfig


def test_database_config_builds_postgres_jdbc_url():
    config = DatabaseConfig(host="db", port=5432, database="theta_fcst")

    assert config.jdbc_url == "jdbc:postgresql://db:5432/theta_fcst"


def test_database_config_reads_environment(monkeypatch):
    monkeypatch.setenv("DB_HOST", "db")
    monkeypatch.setenv("DB_PORT", "15432")
    monkeypatch.setenv("DB_NAME", "demo")
    monkeypatch.setenv("DB_USER", "demo_user")
    monkeypatch.setenv("DB_PASSWORD", "demo_password")
    monkeypatch.setenv("POSTGRES_JDBC_JAR", "/opt/jdbc/postgresql.jar")

    config = DatabaseConfig.from_env()

    assert config.jdbc_url == "jdbc:postgresql://db:15432/demo"
    assert config.user == "demo_user"
    assert config.password == "demo_password"
    assert config.jdbc_jar == "/opt/jdbc/postgresql.jar"

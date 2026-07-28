"""Minimal lib.db replacement for standalone llm-gateway."""

from llm_gateway._secrets import DB_USER, DB_PASSWD

DB_DATABASE = "default"


def get_mysql_executer(database):
    from pymysql.cursors import DictCursor
    import pymysql

    def _conn():
        return pymysql.connect(
            unix_socket="/var/run/mysqld/mysqld.sock",
            user=DB_USER,
            passwd=DB_PASSWD,
            database=database,
            cursorclass=DictCursor,
        )

    def mysql_exec(sql, args=(), disable_foreign_key_constraint=False):
        try:
            conn = _conn()
            cursor = conn.cursor()
            if disable_foreign_key_constraint:
                cursor.execute("SET FOREIGN_KEY_CHECKS=0;")
            if isinstance(sql, (list, tuple)):
                if args and isinstance(args, list) and len(sql) == len(args):
                    for i in range(len(sql)):
                        cursor.execute(sql[i], args[i])
                else:
                    for q in sql:
                        cursor.execute(q)
            else:
                if isinstance(args, list):
                    for arg in args:
                        cursor.execute(sql, arg)
                elif isinstance(args, tuple):
                    cursor.execute(sql, args) if args else cursor.execute(sql)
                else:
                    raise ValueError("args not iterable")
            try:
                res = cursor.fetchall()
            except Exception:
                res = None
            conn.commit()
            return res
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cursor.close()
            conn.close()

    return mysql_exec


mysql_exec = get_mysql_executer(DB_DATABASE)


def mongo_conn(database: str):
    from pymongo import MongoClient
    connection_string = f"mongodb://{DB_USER}:{DB_PASSWD}@127.0.0.1:27017/{database}?authSource=admin"
    client = MongoClient(connection_string, serverSelectionTimeoutMS=10000)
    client.server_info()
    return client[database]

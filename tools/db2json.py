import random

import pandas as pd
from sqlalchemy import create_engine
import json

class PostgreHelper:
    def __init__(self, host, user, passwd, database, port):
        self.host = host
        self.user = user
        self.password = passwd
        self.database = database
        self.port = port

        self.connection = create_engine(
            f"postgresql+psycopg2://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}",
            max_overflow=0,
            pool_size=3,
            pool_timeout=30,
            pool_recycle=3600
        )

    def disconnect(self,):
        self.connection.dispose()

    # 执行查询sql，返回df
    def df_query_sql(self, sql):
        df = pd.read_sql(sql, self.connection)
        return df

    # df批量写入数据
    def df_write_table(self, table, data):
        pd.io.sql.to_sql(data, table, self.connection, schema=self.database, if_exists=self.write_mode,
                            index=False)
        print("write into postgresql finish")

    def delete_one(self, sql):
        with self.connection.connect() as conn:
            execute = conn.exec_driver_sql(sql)
            conn.commit()
        execute.close()

        # 插入一条数据
    def create_one(self, sql, params):
        with self.connection.connect() as conn:
            execute = conn.exec_driver_sql(sql, params)
            conn.commit()
        execute.close()

        # 修改
    def updateById(self, sql, params):
        with self.connection.connect() as conn:
            execute = conn.exec_driver_sql(sql, params)
            conn.commit()
        execute.close()

def connect_to_postgre(config_file="../config/config.json"):
    with open(config_file, "r") as f:
        db_config = json.load(f)

    postgre_helper = PostgreHelper(
        db_config["host"],
        db_config["user"],
        db_config["password"],
        db_config["database"],
        db_config["port"]
    )

    return postgre_helper

def main():
    _db = PostgreHelper(host="localhost", port=5432, database="tool_db", user="postgres", passwd="ZGCATT")
    items = _db.df_query_sql('''SELECT * FROM align_check''')
    outs = []
    for i, item in items.iterrows():
        name = item.get("name")
        addressA = item.get("input_address")
        addressB = item.get("output_address")
        label = item.get("align_label")
        outs.append({
            "sentence1": addressA,
            "sentence2": addressB,
            "label": label
        })
    train_sets, val_sets = [],[]
    for item in outs:
        r = random.random()
        if r < 0.8:
            train_sets.append(item)
        else:
            val_sets.append(item)

    with open("./train.json", 'w', encoding="utf-8") as f:
        json.dump(train_sets, f, ensure_ascii=False, indent=4)
    with open("./dev.json", 'w', encoding="utf-8") as f:
        json.dump(val_sets, f, ensure_ascii=False, indent=4)


    return

if __name__ == '__main__':
    main()
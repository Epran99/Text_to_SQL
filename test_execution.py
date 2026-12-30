from src.evaluation.metrics import execution_accuracy, is_valid_sql
predicted = "SELECT count(*) FROM singer;"
gold = "SELECT count(*) FROM singer"
print(execution_accuracy(predicted, gold, "data/raw/spider/database/concert_singer/concert_singer.sqlite"))
print(is_valid_sql(predicted))

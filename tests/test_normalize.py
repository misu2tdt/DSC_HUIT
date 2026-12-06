from src.normalize import clean_lot, lot_distance, normalize_lot, normalize_text


def test_clean_lot_only_strips_space_and_upper():
    assert clean_lot(" 2210 269454 ") == "2210269454"
    assert clean_lot("dm24a1057") == "DM24A1057"
    assert clean_lot("221O269454") != clean_lot("2210269454")  # B không sửa O->0


def test_normalize_lot_confusables():
    assert normalize_lot("221O269454") == normalize_lot("2210269454")
    assert normalize_lot("l83403") == "183403"
    assert normalize_lot("|83403") == "183403"
    assert normalize_lot("SZGB") == "5268"
    assert normalize_lot("22-10 269454") == "2210269454"


def test_lot_distance():
    assert lot_distance("221O269454", "2210269454") == 0
    assert lot_distance("2210269455", "2210269454") == 1
    assert lot_distance("2210999999", "2210269454") > 1


def test_normalize_text_strips_vietnamese_accents():
    assert normalize_text("Sữa Công Thức  Đặc biệt!") == "sua cong thuc dac biet"

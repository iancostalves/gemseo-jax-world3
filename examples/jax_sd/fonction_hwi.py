# Helper function for Human Welfare Index computation


def compute_hwi(lei,ei,gdpi):
    hwi = (lei+ei+gdpi)/3
    return hwi

class DomainError(ValueError):
    """可显示的领域校验错误。"""


def require(condition, message):
    if not condition:
        raise DomainError(message)

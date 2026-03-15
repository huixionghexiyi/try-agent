"""
Python 自定义装饰器（注解）示例
展示不同类型的装饰器实现
"""

import functools
import time
from typing import Callable, Any


# ==================== 基础装饰器 ====================

def timer(func: Callable) -> Callable:
    """计时装饰器 - 记录函数执行时间"""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"[计时] {func.__name__} 执行时间: {end - start:.4f}秒")
        return result

    return wrapper


# ==================== 带参数的装饰器 ====================

def repeat(times: int = 1):
    """重复执行装饰器 - 可配置重复次数"""

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            results = []
            for i in range(times):
                print(f"[重复] 第 {i + 1}/{times} 次执行")
                result = func(*args, **kwargs)
                results.append(result)
            return results[-1]  # 返回最后一次结果

        return wrapper

    return decorator


def validate_types(**type_map):
    """类型验证装饰器 - 验证参数类型"""

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # 获取函数签名
            import inspect
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()

            # 验证参数类型
            for param_name, param_value in bound_args.arguments.items():
                if param_name in type_map:
                    expected_type = type_map[param_name]
                    if not isinstance(param_value, expected_type):
                        raise TypeError(
                            f"参数 '{param_name}' 应为 {expected_type.__name__} "
                            f"但收到 {type(param_value).__name__}"
                        )

            return func(*args, **kwargs)

        return wrapper

    return decorator


# ==================== 类装饰器 ====================

class CountCalls:
    """调用计数装饰器类"""

    def __init__(self, func: Callable):
        self.func = func
        self.count = 0
        functools.update_wrapper(self, func)

    def __call__(self, *args, **kwargs):
        self.count += 1
        print(f"[计数] {self.func.__name__} 已调用 {self.count} 次")
        return self.func(*args, **kwargs)


# ==================== 缓存装饰器 ====================

def cache(func: Callable) -> Callable:
    """简单缓存装饰器"""

    cache_dict = {}

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # 创建缓存键
        key = str(args) + str(sorted(kwargs.items()))

        if key not in cache_dict:
            print(f"[缓存] 计算 {func.__name__}({args}, {kwargs})")
            cache_dict[key] = func(*args, **kwargs)
        else:
            print(f"[缓存] 命中 {func.__name__}({args}, {kwargs})")

        return cache_dict[key]

    return wrapper


# ==================== 权限检查装饰器 ====================

def require_permission(permission: str):
    """权限检查装饰器"""

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(user, *args, **kwargs):
            if not hasattr(user, 'permissions'):
                raise PermissionError("用户无权限信息")

            if permission not in user.permissions:
                raise PermissionError(f"需要权限: {permission}")

            return func(user, *args, **kwargs)

        return wrapper

    return decorator


# ==================== 示例使用 ====================

class User:
    """测试用户类"""

    def __init__(self, name: str, permissions: list):
        self.name = name
        self.permissions = permissions


@timer
def slow_function():
    """慢函数示例"""
    time.sleep(0.1)
    return "完成"


@repeat(times=3)
def greet(name: str):
    """问候函数"""
    return f"你好, {name}!"


@validate_types(name=str, age=int)
def register(name: str, age: int):
    """注册函数 - 需要类型验证"""
    return f"注册: {name}, {age}岁"


@CountCalls
def fibonacci(n: int) -> int:
    """斐波那契数列"""
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)


@cache
def expensive_calculation(x: int, n: int) -> int:
    """耗时计算示例"""
    print(f"  -> 执行复杂计算 {x}^{n}")
    return x ** n


@require_permission("admin")
def delete_user(user, target_user: str):
    """删除用户 - 需要管理员权限"""
    return f"{user.name} 删除了用户 {target_user}"


# ==================== 测试主程序 ====================

def main():
    print("=" * 50)
    print("1. 计时装饰器测试")
    print("=" * 50)
    slow_function()

    print("\n" + "=" * 50)
    print("2. 重复执行装饰器测试")
    print("=" * 50)
    greet("张三")

    print("\n" + "=" * 50)
    print("3. 类型验证装饰器测试")
    print("=" * 50)
    print(register("李四", 25))
    try:
        register("王五", "invalid")  # 类型错误
    except TypeError as e:
        print(f"错误捕获: {e}")

    print("\n" + "=" * 50)
    print("4. 调用计数装饰器测试")
    print("=" * 50)
    print(f"fibonacci(5) = {fibonacci(5)}")

    print("\n" + "=" * 50)
    print("5. 缓存装饰器测试")
    print("=" * 50)
    print(expensive_calculation(2, 10))
    print(expensive_calculation(2, 10))  # 从缓存读取
    print(expensive_calculation(3, 5))

    print("\n" + "=" * 50)
    print("6. 权限检查装饰器测试")
    print("=" * 50)
    admin = User("管理员", ["admin", "write"])
    guest = User("访客", ["read"])

    print(delete_user(admin, "test_user"))
    try:
        delete_user(guest, "test_user")  # 无权限
    except PermissionError as e:
        print(f"错误捕获: {e}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Logger utility module for FusionControl framework.

日志工具模块 - 提供统一的日志记录功能

This module provides a unified logging interface using Loguru with colorized
output and support for distributed training environments.

本模块使用Loguru提供统一的日志记录接口，支持彩色输出和分布式训练环境。
"""

import sys
import os
import inspect
from typing import Union, Optional
from loguru import logger
import logging

__all__ = ["init_logger", "is_master"]

class InterceptHandler(logging.Handler):
    """Handler to intercept standard logging messages and redirect to Loguru.

    拦截标准logging消息并重定向到Loguru的处理器

    This handler allows libraries using the standard logging module to have
    their messages processed by Loguru with proper formatting.

    此处理器允许使用标准logging模块的库将其消息通过Loguru处理并正确格式化。
    """

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record by redirecting it to Loguru.

        通过重定向到Loguru来发出日志记录

        Args:
            record: The log record to emit.
        """
        # Get corresponding Loguru level if it exists
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Find caller from where originated the logged message
        frame, depth = logging.currentframe(), 2
        while frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())

def is_master() -> bool:
    """Check if the current process is the master process.

    检查当前进程是否为主进程

    Used in distributed training to identify the main process (rank 0 or
    single-process mode).

    在分布式训练中用于识别主进程（rank 0 或单进程模式）。

    Returns:
        True if this is the master process, False otherwise.
    """
    rank = int(os.getenv("RANK", -1))
    return rank in {-1, 0}

def init_logger(
    logger_name: Optional[str] = None,
    log_file: Optional[str] = os.environ.get("LOG_FILE", None),
    log_level: str = os.environ.get("LOG_LEVEL", "INFO").upper(),
    file_mode: str = "w",
    log_style: str = "default",
    console_format: Optional[str] = None,
) -> logger:
    """Initialize a logger using Loguru with colorized formatting.

    使用Loguru初始化带彩色格式的日志记录器

    Configures console and optional file handlers with appropriate formatting
    for distributed training environments.

    为分布式训练环境配置控制台和可选的文件处理器，并设置适当的格式。

    Args:
        logger_name: Logger name (kept for API compatibility, not used by Loguru).
        log_file: Path to log file. If None, only logs to stderr.
        log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        file_mode: File write mode, 'w' for overwrite or 'a' for append.
        log_style: Output style, "default" or "simple" for message-only.
        console_format: Custom format string for console output.

    Returns:
        A configured Loguru logger instance.
    """
    
    # Remove default handler to configure from scratch
    logger.remove()
    
    # 1. Configure Colors (Mimic colorlog style)
    # Loguru allows defining colors for each level using markup
    try:
        logger.level("TRACE", color="<cyan>")
        logger.level("DEBUG", color="<cyan>")
        logger.level("INFO", color="<green>")
        logger.level("SUCCESS", color="<green><bold>")
        logger.level("WARNING", color="<yellow>")
        logger.level("ERROR", color="<red>")
        logger.level("CRITICAL", color="<RED><bold><bg white>")
    except Exception:
        # In case levels are already defined or immutable in some context
        pass

    # 2. Define Format
    # <level> tag uses the color associated with the level for that segment

    if log_style == "simple":
        console_format = "{message}"

    console_format = console_format if console_format is not None else (
        "<black>{time:YYYY-MM-DD HH:mm:ss}</black> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )

    # 3. Console Handler
    if is_master():
        logger.add(
            sys.stderr,
            format=console_format,
            level=log_level,
            colorize=True,  # Enable colors
            enqueue=True    # Asynchronous logging
        )
    else:
        # Non-master ranks only log errors to avoid clutter
        logger.add(
            sys.stderr,
            format=console_format,
            level="ERROR",
            colorize=True,
            enqueue=True
        )

    # 4. File Handler (No colors in file usually, or keep if viewer supports it. Standard is no color for files)
    if log_file and is_master():
        logger.add(
            log_file,
            rotation="100 MB", 
            retention="30 days",
            level=log_level,
            mode=file_mode,
            format=console_format,
            colorize=False, # Plain text for files
            enqueue=True
        )

    # 5. Redirect standard logging to Loguru
    # This ensures libraries using 'logging' (like torch, matplotlib) also get formatted
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    
    # 6. Compatibility 
    if logger_name:
        # Return a bound logger if name is provided, though strictly not necessary 
        # as Loguru automatically captures module names.
        # using .bind(name=...) forces the 'name' field to be static, 
        # which might not be desired if we want real module names. 
        # So we return the standard logger.
        pass

    return logger

# Compatibility alias
get_logger = init_logger

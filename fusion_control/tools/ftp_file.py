# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/19
# @maintainer: zhangyapenge@enn.cn
#
"""FTP file utilities for basic inspection and download.

FTP 文件工具，提供基础的路径/文件检查与下载能力。

This module wraps common FTP interactions, including path checks, file checks,
and file download helpers for simple automation flows.

本模块封装常见 FTP 交互能力，包括路径检查、文件检查与下载，便于自动化脚本使用。

Example:
    Check and download a file::

        from fusion_control.tools.ftp_file import ftp_file_exists, copy_file

        if ftp_file_exists("127.0.0.1", "user", "pass", "/data/demo.txt"):
            copy_file("/data/demo.txt", "127.0.0.1", "user", "pass", "./downloads")
"""
import os
import numpy as np
from ftplib import FTP
import ftplib


def ftp_path_exists(ftp, file_path):
    """Check whether a path exists on the FTP server.

    检查 FTP 服务器上的路径是否存在。

    Args:
        ftp: FTP connection object.
        file_path: Path to check.

    Returns:
        bool: True if the path exists, otherwise False.
    """
    try:
        ftp.cwd(file_path)  # 尝试改变当前工作目录到指定路径
        return True
    except ftplib.error_perm as e:
        print("Path does not exist.")
        print(e)
        return False


# 定义一个函数，用于检查FTP服务器上的文件是否存在
def ftp_file_exists(ip_address, user_name, password, file_path):
    """Check whether a file exists on the FTP server.

    检查 FTP 服务器上的文件是否存在。

    Args:
        ip_address: FTP server address.
        user_name: Login username.
        password: Login password.
        file_path: File path to check.

    Returns:
        bool: True if the file exists, otherwise False.
    """
    try:
        # 从路径中提取文件名和目录
        filename = file_path[file_path.rfind('/') + 1:]
        file_dir = os.path.dirname(file_path)
        
        ftp = FTP()
        # 连接到 FTP 服务器
        ftp.connect(ip_address)
        # 使用用户名和密码登录
        ftp.login(user_name, password)
        
        # 切换到文件所在目录
        if ftp_path_exists(ftp, file_dir):
            # 获取目录中的文件列表
            file_list = ftp.nlst()
            file_exists = filename in file_list
        else:
            file_exists = False
            
        ftp.quit()
        return file_exists
    except Exception as e:
        print(f"检查文件是否存在时出错: {e}")
        return False


# 定义一个函数，用于从FTP服务器复制文件到本地
def copy_file(file_path, ip_address, user_name, password, local_dir):
    """Download a file from the FTP server to a local directory.

    从 FTP 服务器下载文件到本地目录。

    Args:
        file_path: File path to download.
        ip_address: FTP server address.
        user_name: Login username.
        password: Login password.
        local_dir: Local directory to save.

    Returns:
        bool: True if download succeeds, otherwise False.
    """
    try:
        # 从路径中提取文件名
        filename = file_path[file_path.rfind('/') + 1:]
        # 初始化文件目录变量        file_dir = ''
        # 判断路径中是否以斜杠结尾，并据此提取文件目录
        if file_path.endswith('/'):
            file_dir = file_path[:-1]
        else:
            file_dir = os.path.dirname(file_path)

        ftp = FTP()
        # 设置调试级别为2，用于输出调试信息
        ftp.set_debuglevel(2)
        # 连接到 FTP 服务器
        ftp.connect(ip_address)
        # 使用用户名和密码登录
        ftp.login(user_name, password)
        # 设置缓冲区大小为1024字节
        bufsize = 1024

        if ftp_path_exists(ftp, file_dir):
            # print('-------')
            # print(file_dir)
            # print(filename)
            # print('-------')

            # 以二进制写模式打开文件
            if not os.path.exists(local_dir):
                os.makedirs(local_dir, exist_ok=True)
            local_path = os.path.join(local_dir, filename)
            file_handle = open(local_path, "wb")
            # 从 FTP 服务器下载文件
            ftp.retrbinary(f"RETR {filename}", file_handle.write, bufsize)
            file_handle.close()
        else:
            return False

        ftp.quit()
        ftp.set_debuglevel(0)
        return True
    except Exception as e:
        return False

"""
会话管理数据库模块
支持多会话保存、切换、继续对话等功能
"""

import sqlite3
import os
import uuid
from datetime import datetime
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class ConversationDB:
    """会话数据库管理类"""

    def __init__(self, db_path: str = None):
        if db_path is None:
            # 默认存储在 data 目录下
            data_dir = os.path.join(os.path.dirname(__file__), "data")
            os.makedirs(data_dir, exist_ok=True)
            db_path = os.path.join(data_dir, "conversations.db")

        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """初始化数据库表"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # 会话表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    kb_name TEXT DEFAULT 'default',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # 消息表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                )
            ''')

            # 创建索引加速查询
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                ON messages(conversation_id)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
                ON conversations(updated_at DESC)
            ''')

            conn.commit()
            logger.info(f"Conversation database initialized at {self.db_path}")

    def create_conversation(self, title: str = None, kb_name: str = "default") -> str:
        """创建新会话，返回会话 ID"""
        conv_id = str(uuid.uuid4())[:8]  # 使用短 ID 便于显示

        if title is None:
            title = f"新对话 {datetime.now().strftime('%m-%d %H:%M')}"

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO conversations (id, title, kb_name, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (conv_id, title, kb_name, datetime.now(), datetime.now()))
            conn.commit()

        logger.info(f"Created conversation: {conv_id} - {title}")
        return conv_id

    def get_conversation(self, conv_id: str) -> Optional[Dict]:
        """获取会话信息"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('''
                SELECT id, title, kb_name, created_at, updated_at
                FROM conversations WHERE id = ?
            ''', (conv_id,))
            row = cursor.fetchone()

            if row:
                return dict(row)
            return None

    def list_conversations(self, kb_name: str = None, limit: int = 50) -> List[Dict]:
        """列出所有会话，按更新时间倒序"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            if kb_name:
                cursor.execute('''
                    SELECT id, title, kb_name, created_at, updated_at
                    FROM conversations
                    WHERE kb_name = ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                ''', (kb_name, limit))
            else:
                cursor.execute('''
                    SELECT id, title, kb_name, created_at, updated_at
                    FROM conversations
                    ORDER BY updated_at DESC
                    LIMIT ?
                ''', (limit,))

            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def update_conversation_title(self, conv_id: str, title: str) -> bool:
        """更新会话标题"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE conversations SET title = ?, updated_at = ?
                WHERE id = ?
            ''', (title, datetime.now(), conv_id))
            conn.commit()
            return cursor.rowcount > 0

    def delete_conversation(self, conv_id: str) -> bool:
        """删除会话及其所有消息"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # 先删除消息（虽然 CASCADE 会自动处理，但显式删除更安全）
            cursor.execute('DELETE FROM messages WHERE conversation_id = ?', (conv_id,))
            cursor.execute('DELETE FROM conversations WHERE id = ?', (conv_id,))
            conn.commit()
            logger.info(f"Deleted conversation: {conv_id}")
            return cursor.rowcount > 0

    def add_message(self, conv_id: str, role: str, content: str) -> int:
        """添加消息到会话"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # 添加消息
            cursor.execute('''
                INSERT INTO messages (conversation_id, role, content, timestamp)
                VALUES (?, ?, ?, ?)
            ''', (conv_id, role, content, datetime.now()))

            # 更新会话的 updated_at
            cursor.execute('''
                UPDATE conversations SET updated_at = ? WHERE id = ?
            ''', (datetime.now(), conv_id))

            conn.commit()
            return cursor.lastrowid

    def get_messages(self, conv_id: str) -> List[Dict]:
        """获取会话的所有消息"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('''
                SELECT role, content, timestamp
                FROM messages
                WHERE conversation_id = ?
                ORDER BY timestamp ASC
            ''', (conv_id,))
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def get_messages_as_gradio_history(self, conv_id: str) -> List[Dict]:
        """获取会话消息，格式化为 Gradio Chatbot 需要的格式"""
        messages = self.get_messages(conv_id)
        # Gradio Chatbot 格式: [{"role": "user/assistant", "content": "..."}]
        return messages

    def get_conversation_count(self) -> int:
        """获取会话总数"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) FROM conversations')
            return cursor.fetchone()[0]

    def auto_title_from_first_message(self, conv_id: str):
        """根据第一条用户消息自动生成标题"""
        messages = self.get_messages(conv_id)
        for msg in messages:
            if msg['role'] == 'user':
                # 取前 30 个字符作为标题
                title = msg['content'][:30]
                if len(msg['content']) > 30:
                    title += "..."
                self.update_conversation_title(conv_id, title)
                return title
        return None

    def export_conversation(self, conv_id: str, format: str = "markdown") -> str:
        """导出会话为指定格式"""
        conv = self.get_conversation(conv_id)
        if not conv:
            return "会话不存在"

        messages = self.get_messages(conv_id)

        if format == "markdown":
            output = f"# {conv['title']}\n\n"
            output += f"- 知识库: {conv['kb_name']}\n"
            output += f"- 创建时间: {conv['created_at']}\n\n"
            output += "---\n\n"

            for msg in messages:
                role = "**用户**" if msg['role'] == 'user' else "**助手**"
                output += f"{role}:\n\n{msg['content']}\n\n---\n\n"

            return output

        elif format == "json":
            import json
            export_data = {
                "conversation": conv,
                "messages": messages
            }
            return json.dumps(export_data, ensure_ascii=False, indent=2)

        return "不支持的格式"


# 全局单例
_conversation_db = None


def get_conversation_db() -> ConversationDB:
    """获取会话数据库单例"""
    global _conversation_db
    if _conversation_db is None:
        _conversation_db = ConversationDB()
    return _conversation_db

# InterviewSys · 智能面试辅导后端

为[面试工作台和管理后台](https://github.com/NeviNa-hub/InterviewSys)提供 FastAPI 接口。知识问答通过 RAG 检索文档，面试 Agent 结合岗位、简历和会话记录生成问题、追问与报告。

## 技术栈

| 模块 | 技术 |
|---|---|
| Web 服务 | Python、FastAPI、Uvicorn、Cookie 会话、NDJSON 流式响应 |
| 模型与检索 | LangChain、LangGraph、Chroma、对话与嵌入模型 API |
| 数据与观测 | SQLite、JSON；可选 MySQL、SQLAlchemy、Alembic、Redis 和 LangSmith |

## 代码目录

| 路径 | 职责 |
|---|---|
| `main.py`、`routers/` | 应用入口、工作台与管理后台接口 |
| `agent/`、`rag/` | 面试流程、工具调用、知识检索 |
| `model/`、`prompts/`、`config/` | 模型初始化、提示词、业务配置 |
| `services/`、`infrastructure/`、`utils/` | 工作区、业务数据、运行状态及文件处理 |
| `data/`、`migrations/` | 知识资料、本地数据与数据库迁移 |
| `tests/`、`evaluation/`、`deploy/` | 测试、评估及 Linux 部署样例 |

## 核心接口

请求字段和响应结构见服务的 `/docs`。两个流式对话接口均通过 NDJSON 分段返回内容。

### 服务与初始化

| 操作 | 方法 | 路径 |
|---|---|---|
| 查询服务入口 | GET | `/` |
| 检查服务健康状态 | GET | `/api/health` |
| 加载工作台首屏数据 | GET | `/api/bootstrap` |

### 用户认证

| 操作 | 方法 | 路径 |
|---|---|---|
| 注册并建立会话 | POST | `/api/auth/register` |
| 登录 | POST | `/api/auth/login` |
| 登出 | POST | `/api/auth/logout` |
| 查询当前登录用户 | GET | `/api/auth/me` |

### 工作区与项目

| 操作 | 方法 | 路径 |
|---|---|---|
| 加载候选人状态 | POST | `/api/candidate/load` |
| 更新新手引导状态 | POST | `/api/workspace/onboarding` |
| 创建项目 | POST | `/api/workspace/projects` |
| 重命名项目 | PUT | `/api/workspace/projects/{project_id}` |
| 切换当前项目 | POST | `/api/workspace/projects/{project_id}/activate` |
| 切换项目置顶状态 | POST | `/api/workspace/projects/{project_id}/pin` |
| 删除项目 | DELETE | `/api/workspace/projects/{project_id}` |

### 项目内的会话

| 操作 | 方法 | 路径 |
|---|---|---|
| 创建会话 | POST | `/api/workspace/projects/{project_id}/conversations` |
| 重命名会话 | PUT | `/api/workspace/conversations/{conversation_id}` |
| 切换当前会话 | POST | `/api/workspace/conversations/{conversation_id}/activate` |
| 切换会话置顶状态 | POST | `/api/workspace/conversations/{conversation_id}/pin` |
| 设置会话模式 | POST | `/api/workspace/conversations/{conversation_id}/mode` |
| 删除会话 | DELETE | `/api/workspace/conversations/{conversation_id}` |

### 知识库与简历

| 操作 | 方法 | 路径 |
|---|---|---|
| 清空问答记录 | POST | `/api/qa/clear` |
| 更新LangSmith配置 | POST | `/api/langsmith/config` |
| 查询天气 | GET | `/api/weather` |
| 导入知识文件 | POST | `/api/knowledge/import` |
| 上传简历 | POST | `/api/resume/upload` |
| 清除简历 | POST | `/api/resume/clear` |

### 面试与报告

| 操作 | 方法 | 路径 |
|---|---|---|
| 开始面试 | POST | `/api/interview/start` |
| 结束面试 | POST | `/api/interview/end` |
| 生成本次面试报告 | POST | `/api/interview/report` |
| 下载本次面试报告 | GET | `/api/interview/report/download` |

### 历史面试

| 操作 | 方法 | 路径 |
|---|---|---|
| 列出历史面试 | GET | `/api/history/interviews` |
| 查看历史面试详情 | GET | `/api/history/interviews/{record_id}` |
| 恢复历史面试到当前会话 | POST | `/api/history/interviews/{record_id}/restore` |
| 下载历史报告 | GET | `/api/history/interviews/{record_id}/download` |

### 岗位、对话与运行恢复

| 操作 | 方法 | 路径 |
|---|---|---|
| 列出面试岗位 | GET | `/api/roles` |
| 发送知识问答 | POST | `/api/qa/chat` |
| 流式知识问答 | POST | `/api/qa/chat/stream` |
| 提交面试回答 | POST | `/api/interview/message` |
| 流式提交面试回答 | POST | `/api/interview/message/stream` |
| 恢复已完成的面试运行结果 | POST | `/api/interview/runs/{run_id}/recover` |

### 平台管理

| 操作 | 方法 | 路径 |
|---|---|---|
| 查询当前平台用户 | GET | `/api/platform/me` |
| 查看后台汇总指标 | GET | `/api/platform/dashboard` |
| 获取图表数据 | GET | `/api/platform/charts` |
| 列出用户 | GET | `/api/platform/users` |
| 更新用户角色 | PUT | `/api/platform/users/{user_id}/role` |
| 列出组织 | GET | `/api/platform/organizations` |
| 创建组织 | POST | `/api/platform/organizations` |

### Agent观测与业务记录

| 操作 | 方法 | 路径 |
|---|---|---|
| 列出Agent运行记录 | GET | `/api/platform/agent-runs` |
| 查看运行详情 | GET | `/api/platform/agent-runs/{run_id}` |
| 取消运行 | POST | `/api/platform/agent-runs/{run_id}/cancel` |
| 查询评估数据 | GET | `/api/platform/evaluations` |
| 列出面试任务 | GET | `/api/platform/interview-tasks` |
| 列出平台报告 | GET | `/api/platform/reports` |

### 平台配置

| 操作 | 方法 | 路径 |
|---|---|---|
| 查看平台配置 | GET | `/api/platform/configuration` |
| 按岗位查询模板配置 | GET | `/api/platform/templates/profile/{role_name}` |
| 创建面试模板 | POST | `/api/platform/templates` |
| 添加题目 | POST | `/api/platform/questions` |
| 创建提示词版本 | POST | `/api/platform/prompts` |

## 环境与启动

以下以 Linux 服务器为例，在后端仓库根目录执行。

**首次准备**

```bash
python3 -m venv .interviewVenv
source .interviewVenv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

编辑 `.env`，填写实际服务提供商的 `DEEPSEEK_API_KEY` 和 `EMBEDDING_API_KEY`，核对两组模型名和 API 地址。默认 `ENABLE_PLATFORM_DB=false`，基础数据使用 SQLite 和 JSON。需要 MySQL 平台数据时，先创建数据库，配置 `DATABASE_URL` 和 `ENABLE_PLATFORM_DB=true`，再执行 `alembic upgrade head`。启用 Redis 时配置可用的 `REDIS_URL`。

在服务器上更新代码，执行：git pull --ff-only

**启动服务**

```bash
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8080
```

后续启动直接执行同一条命令。服务器本机访问 `http://127.0.0.1:8080/api/health` 检查服务，访问 `/docs` 查看接口。

**正式部署**

使用 [systemd 服务样例](deploy/systemd/interviewsys-api.service.example) 管理进程，使用 [Nginx 网关样例](deploy/nginx/interviewsys.conf.example) 转发 `/api/`。按实际情况调整服务账户、仓库目录、域名和监听端口。安装配置后执行 `systemctl daemon-reload`、`systemctl enable --now interviewsys-api`，并在 `nginx -t` 通过后重载 Nginx。此后更新代码可执行 `systemctl restart interviewsys-api`。

网关样例仅提供 API。前端如部署在同一站点，需要另外配置静态文件目录。部署完成后，从前端所在机器访问网关的 `/api/health` 核对连通性。

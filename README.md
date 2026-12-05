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
| `main.py` | FastAPI 应用入口、生命周期、中间件与路由注册 |
| `database.py` | 数据库引擎、会话与事务管理 |
| `models/` | SQLAlchemy ORM 业务表定义，包括表名、字段、主外键和关联关系，按业务拆分文件 |
| `schemas/` | Pydantic 接口数据模型，用于请求校验和响应结构定义 |
| `crud/` | 数据查询、新增、修改、删除与持久化 |
| `services/` | 组织业务流程，协调数据访问、Agent 与其他服务 |
| `routers/` | 接收 HTTP 请求、调用业务逻辑并返回响应 |
| `agent/` | 面试 Agent、流程编排、工具调用与模型初始化 |
| `agent/rag/` | 文档切片、向量索引与知识检索 |
| `agent/prompts/` | 问答、面试和报告提示词 |
| `core/`、`core/config/` | 环境配置、缓存、运行状态存储及 YAML 业务配置 |
| `utils/` | 文件处理、日志等公共工具 |
| `migrations/` | 数据库表结构的版本迁移 |
| `scripts/`、`scripts/evaluation/` | 数据维护、迁移与 Agent 质量评估脚本 |
| `tests/` | 自动化测试 |
| `deploy/` | Linux 服务与网关部署配置样例 |
| `data/`、`logs/` | 本地数据、上传资料及运行日志 |

`models/` 定义表结构，实际业务数据保存在数据库中。接口通常由 `routers/` 接收请求，经 `schemas/` 校验后调用 `services/` 处理业务，再通过 `crud/` 访问数据。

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
| 切换工作台模式 | POST | `/api/workspace/modes/{mode}/activate` |
| 更新主题偏好 | PUT | `/api/preferences/theme` |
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
| 查询面试启动状态 | GET | `/api/interview/start/status` |
| 结束面试 | POST | `/api/interview/end` |
| 生成本次面试报告 | POST | `/api/interview/report` |
| 查询报告生成状态 | GET | `/api/interview/report/status` |
| 下载本次面试报告 | GET | `/api/interview/report/download` |

### 历史面试

| 操作 | 方法 | 路径 |
|---|---|---|
| 列出历史面试 | GET | `/api/history/interviews` |
| 查看历史面试详情 | GET | `/api/history/interviews/{record_id}` |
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

## 持久化后台任务

面试启动、报告生成先将任务参数与运行快照写入 `data/tasks.db`，再由应用生命周期启动的消费者执行。接口继续返回 `run_id`，前端沿用状态轮询。

消费者使用操作系统文件锁，同一目录下仅一个进程消费任务。进程退出后文件锁自动释放，下一消费者将未完成任务重新排队。任务按至少一次执行，重启后从任务入口重新执行，模型请求可能重新产生费用。已完成的运行快照会被复用。SQLite 队列适用于单机部署，多服务器部署需使用共享任务队列。

`data/tasks.db` 与 `data/tasks.lock` 属于运行数据。任务参数包含用户上下文、简历与对话，应限制服务器文件访问权限。

## 环境与启动

以下命令在 Linux 服务器执行。虚拟环境目录为项目内的 `.interviewVenv`。

### 首次准备

已有虚拟环境时跳过创建步骤。已有 .env 时保留原配置。

```bash
python3 -m venv .interviewVenv
source .interviewVenv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

编辑 `.env`，填写 `DEEPSEEK_API_KEY` 和 `EMBEDDING_API_KEY`，核对对应的模型名和 API 地址。默认 `ENABLE_PLATFORM_DB=false`，基础数据使用 SQLite 和 JSON。启用 MySQL 时，先创建数据库，配置 `DATABASE_URL` 和 `ENABLE_PLATFORM_DB=true`，再执行 `.interviewVenv/bin/alembic upgrade head`。使用 Redis 时配置可用的 `REDIS_URL`。

### 手动启动与排查

```bash
source .interviewVenv/bin/activate
python -m uvicorn main:app --host 127.0.0.1 --port 8080
```

Uvicorn 在当前终端前台运行，日志直接显示在终端，按 Ctrl+C 停止。适合首次检查配置和排查问题。另开终端执行 `curl -f http://127.0.0.1:8080/api/health` 检查健康状态，接口文档位于 `http://127.0.0.1:8080/docs`。

### 后续手动启动与停止

每次运行时进入项目目录，执行上面的 Uvicorn 命令即可。虚拟环境通过完整路径调用，无需先 activate。退出 SSH 或关闭终端可能使前台服务停止，需要再次手动启动。

更新代码后，先在原终端按 Ctrl+C 停止进程，再执行以下命令并重新启动。

```bash
git pull --ff-only
# requirements.txt 有变化时执行
source .interviewVenv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8080
```

前端远程访问仍需网关转发 /api 到此服务。服务器上配好 Nginx 后，手动重启 Uvicorn 时可继续使用同一网关地址。

systemd 是可选的进程管理方式，需要开机启动或自动重启时再使用 deploy 中的样例。

### 正式部署

正式部署同样运行 Uvicorn，但由 systemd 管理进程，提供开机启动、退出后重启和集中日志。Nginx 提供浏览器可访问的网关，并把 /api/ 请求转发到服务器内部的 8080 端口。

1. 安装 [systemd 服务样例](deploy/systemd/interviewsys-api.service.example)。样例已填写当前项目路径和虚拟环境，安装前将 `User=interviewsys` 替换为服务器上实际用于运行服务的账户，并确认该账户能读取代码和 .env、写入数据与日志目录。
2. 如果此前手动运行了 Uvicorn，先在对应终端按 Ctrl+C 释放 8080 端口，再安装并启动服务。

```bash
sudo cp deploy/systemd/interviewsys-api.service.example /etc/systemd/system/interviewsys-api.service
sudo systemctl daemon-reload
sudo systemctl enable --now interviewsys-api
sudo systemctl status interviewsys-api --no-pager
curl -f http://127.0.0.1:8080/api/health
```

3. 按服务器的 Nginx 配置目录安装 [网关样例](deploy/nginx/interviewsys.conf.example)，修改域名和监听端口。多个项目共用服务器时，为面试系统分配独立域名或端口。通过 `sudo nginx -t` 检查配置后，执行 `sudo systemctl reload nginx`。
4. 从前端所在电脑访问实际网关的 `/api/health`，确认返回成功。将该网关地址填写到前端的 `INTERVIEW_API_TARGET`。Nginx 样例提供 API 网关，静态前端部署还需配置 dist 目录和路由回退。
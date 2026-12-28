# ComfyUI-PoseAtlas-Browser

为 [HRuiCcc/RuiC-PoseAtlas](https://github.com/HRuiCcc/RuiC-PoseAtlas) 打造的 **ComfyUI 全图鉴可视化素材浏览器与多选插件**，可在 ComfyUI 内直接浏览、检索并挑选全部 **4,345 条素材**（衣装 1,407 套 + 姿势 288 组 / 1,439 张多视角 + 人像 1,499 张）。

## 核心功能

- **全屏图鉴浏览器**：在节点上点击「打开全图鉴浏览器」或任意预览卡片，即可弹出全屏三图鉴网格浏览器：
  - **衣装（1,407 套）**：按季节（8 类）、品类（10 类）、色系（22 色）筛选，支持中 / 英 / 日三语 86 个单品标签关键词搜索（如 `蕾丝`、`dress`、`SXY-0039`）。
  - **姿势（288 组 / 1,439 张）**：支持按系列 / 分类 / 视角筛选，支持「按姿势组」卡片内直接切换 **正面 / 斜侧 / 侧面 / 俯视 / 仰视** 五个视角，或展开全部单张浏览。
  - **人像（1,499 张）**：按分区（脸部 / 造型）与发型（短发 / 中发 / 中长发 / 长发）筛选。
- **大图预览 + 多选组合栏**：支持点 `🔍` 查看全尺寸原图与完整标签；底部常驻组合托盘，跨标签页同时选好 **人像 + 衣装 + 姿势** 后一键应用到节点。
- **多 CDN 容错 + 本地磁盘缓存**：自动从 jsDelivr / GitHub Pages / GitHub Raw 按需拉取索引与图片，缓存到 `.cache/` 目录，二次浏览与出图秒开，无需手动下载 GB 级素材包。

## 提供节点（分类：`PoseAtlas Browser`）

1. **`PoseAtlas 全图鉴多选浏览器` (`PoseAtlasComboBrowser`)**
   - 同时浏览并多选 **人像 (`portrait`) + 衣装 (`costume`) + 姿势 (`pose`)**
   - 输出：`portrait`、`costume`、`pose`（`IMAGE`）、对应 3 个 `MASK`、`selected_info`（JSON 详情）、`costume_tags`（衣装标签文本）
2. **`PoseAtlas 单图鉴浏览器` (`PoseAtlasSingleBrowser`)**
   - 轻量单图输出节点，适合仅需挑衣装（如 MiniMax-H3-Image 换装）或仅需挑姿势的场景
   - 输出：`image` (`IMAGE`)、`mask` (`MASK`)、`asset_id` (`STRING`)、`asset_info` (`STRING`)

## 安装方法

1. 将整个 `ComfyUI-PoseAtlas-Browser` 文件夹复制到你的 `ComfyUI/custom_nodes/` 目录下（确保目录内直接包含 `__init__.py`）：
   ```text
   ComfyUI/
   └── custom_nodes/
       └── ComfyUI-PoseAtlas-Browser/
           ├── __init__.py
           ├── atlas_store.py
           ├── api.py
           ├── nodes.py
           └── web/
               └── poseatlas_browser.js
   ```
2. 重启 ComfyUI，并在浏览器按 `Ctrl + F5` 刷新前端脚本。
3. 双击画布搜索 **`PoseAtlas`**，即可添加 `PoseAtlas 全图鉴多选浏览器` 或 `PoseAtlas 单图鉴浏览器`。

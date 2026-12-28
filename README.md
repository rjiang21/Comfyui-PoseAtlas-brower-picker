# ComfyUI-PoseAtlas-Browser

为 [HRuiCcc/RuiC-PoseAtlas](https://github.com/HRuiCcc/RuiC-PoseAtlas) 打造的 **ComfyUI 全图鉴可视化素材浏览器与多选插件**，可在 ComfyUI 内直接浏览、检索并挑选全部 **4,345 条素材**（衣装 1,407 套 + 姿势 288 组 / 1,439 张多视角 + 人像 1,499 张）。 所有敏感动作不再靠标签处理，所有敏感动作靠对动作的描述进行洗白。
### 感谢Antigravity
做到了一字没写，一点不懂的情况下完全靠Antigravity写出的plugin,再次感谢Antigravity.

## 核心功能

- **全屏图鉴浏览器**：在节点上点击「打开全图鉴浏览器」或任意预览卡片，即可弹出全屏三图鉴网格浏览器：
  - **衣装（1,407 套）**：按季节（8 类）、品类（10 类）、色系（22 色）筛选，支持中 / 英 / 日三语 86 个单品标签关键词搜索（如 `蕾丝`、`dress`、`SXY-0039`）。
  - **姿势（288 组 / 1,439 张）**：支持按系列 / 分类 / 视角筛选，支持「按姿势组」卡片内直接切换 **正面 / 斜侧 / 侧面 / 俯视 / 仰视** 五个视角，或展开全部单张浏览。
  - **人像（1,499 张）**：按分区（脸部 / 造型）与发型（短发 / 中发 / 中长发 / 长发）筛选。
- **大图预览 + 多选组合栏**：支持点 `🔍` 查看全尺寸原图与完整标签；底部常驻组合托盘，跨标签页同时选好 **人像 + 衣装 + 姿势** 后一键应用到节点。
- **敏感动作处理**: 取消对敏感标签的依赖，所有敏感动作全部用动作描写洗白，文件在 `pose_geometry.json` 查询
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

## 使用方法

1. 底图原图 - 选择原图
2. PoseAtlas 全图鉴多选浏览器 (自动 3 步背景解耦 + 16 模式) - 选择脸部，衣装，姿势
3. PoseAtlas 全图鉴多选浏览器 - background mode - 选择keep_scene - 生成图将保留背景， 选择clean_studio,生成图将忽略背景只展现人物 （抠图）
4. PoseAtlas 全图鉴多选浏览器 - style_mode - 选择match_source - 生成图将保留原画的风格， 选择photorealstic，生成图将呈现为真实照片感，选择anime_2d，生成图将呈现动漫感。
5. 如果脸部，衣装，姿势都不选择，并且选择anime_2d，可以将真实照片动漫化。
6. 增强提示词开关(可选) - 默认关闭，Node #61
图像不清因为截图软件的问题
![image](files/../asset/result.png)
原图 ![image](files/../asset/anime_full_body_sample1.jpg)
生成图 ![image](files/../asset/output.png)

## 姿势图鉴：英文名称直接含敏感词的代码（共 21 组）

### 1. full-sexy

| 代码 | 中文名 | 原始英文标签 |
| --- | --- | --- |
| `full_sexy_P006` | 手扶墙顶胯（站立后入待位） | `Hand on wall, hips out (standing rear-entry ready)` |
| `full_sexy_P010` | 站立挤胸 | `Standing, breasts pressed together` |
| `full_sexy_P027` | 鸭子坐・双手前撑挤胸 | `W-sit, hands forward, breasts together` |
| `full_sexy_P036` | 骑乘风・开膝双手前撑・沉胯 | `Cowgirl-style, knees open, hands forward, hips down` |
| `full_sexy_P037` | 骑乘风・开膝沉胯・撩发 | `Cowgirl-style, knees open, hips down, hair sweep` |
### 2. upper80v2

| 代码 | 中文名 | 原始英文标签 |
| --- | --- | --- |
| `upper80v2_P028` | 手肘挤胸・扭转腰身 | `Elbows squeezing, waist twisted` |
| `upper80v2_P029` | 耸肩挤胸（双手下方交叠） | `Shoulders up, breasts together, hands stacked low` |
| `upper80v2_P031` | 双手自下托起 | `Cupping from below with both hands` |
| `upper80v2_P033` | 前臂竖立・从两侧夹紧 | `Forearms vertical, squeezing from both sides` |
| `upper80v2_P037` | 双手从两侧挤胸 | `Squeezing breasts from both sides` |
| `upper80v2_P042` | 单手挤胸・单手抚发 | `One hand squeezing, one in the hair` |
| `upper80v2_P045` | 后仰・双臂夹紧 | `Leaning back, arms squeezing` |
| `upper80v2_P051` | 双手捧胸 | `Cupping breasts with both hands` |
| `upper80v2_P052` | 双手揉胸 | `Massaging breasts with both hands` |
| `upper80v2_P053` | 手掌遮掩（双手遮蔽） | `Hands covering, hand bra` |
| `upper80v2_P055` | 单手揉胸・单手撩发 | `One hand massaging, one sweeping hair` |
| `upper80v2_P059` | 手指沿胸下缘滑动 | `Fingers tracing under the bust` |
| `upper80v2_P061` | 指尖遮掩胸前 | `Fingertips covering the nipples` |
| `upper80v2_P072` | 双手向内挤并挺出 | `Hands squeezing and pushing out` |
| `upper80v2_P077` | 背后解挂钩动作 | `Unhooking the bra from behind` |
| `upper80v2_P079` | 手探入胸前沟壑 | `Hand into the cleavage` |

## 姿势图鉴：按敏感分类归档的全部代码范围
| 分类名 | 数量 | 代码列表 / 范围 |
| --- | --- | --- |
| 性感全身系列（`full_sexy`） | 80 组 | `full_sexy_P001` ～ `full_sexy_P080` |
| 挤胸・强调事业线系 | 25 组 | `upper80v2_P026` ～ `upper80v2_P050` |
| 性感・大胆系 | 30 组 | `upper80v2_P051` ～ `upper80v2_P080` |
| 双人 · 正常位（传教士） | 11 组 | `pair60_P003, P004, P011, P017, P022, P024, P026, P040, P043, P059, P060` |
| 双人 · 后入位 | 7 组 | `pair60_P007, P013, P014, P041, P045, P048, P061` |
| 双人 · 骑乘位 | 6 组 | `pair60_P018, P021, P023, P031, P037, P046` |
| 双人 · 贴身系列 | 6 组 | `pair60_P049, P050, P051, P054`（立位贴身）、`pair60_P055`（坐位贴身）、`pair60_P058`（贴身） |

## 衣装图鉴：偏敏感分类概览（共 393 套）
- 内衣（lingerie）：199 套（编号前缀 LNG-）
- 性感（sexy）：140 套（编号前缀 SXY-）
- 泳装（swimwear）：54 套（编号前缀 SWM-）

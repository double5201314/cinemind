"""CineMind M3 - 风格特征检索（实验性，未接入主流水线）。

状态说明
--------
本包提供参考图的色彩特征提取（feature_extractor）与 Top-K 风格匹配
（style_matcher）的**实验性实现**，当前**未接入** `agent/workflow.py` 主流程。

主流程实际采用的风格决策是：`agent/grading_planner.SCENE_STYLE_PRIOR`
（按场景类别从 4 个内置风格 JSON 中选一个）+ 用户显式指定。

保留本包是为后续"参考图驱动调色"预留接口；`assets/style_reference/`
参考图库为空，因此即便调用也无实际匹配来源。若需启用，请：
1. 在 assets/style_reference/ 放入授权参考图；
2. 在 workflow 的 M3 步骤调用 style_matcher 并替换 SCENE_STYLE_PRIOR 分支。
"""

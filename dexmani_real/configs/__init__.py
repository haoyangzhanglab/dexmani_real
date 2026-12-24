"""实验参数和设备标定共用的严格标量类型。"""

from typing import Annotated

from pydantic import ConfigDict, Field, StrictFloat, StrictInt, StrictStr, StringConstraints

RULES = ConfigDict(extra="forbid", allow_inf_nan=False)
Positive = Annotated[StrictFloat, Field(gt=0)]
Nonnegative = Annotated[StrictFloat, Field(ge=0)]
Count = Annotated[StrictInt, Field(gt=0)]
Index = Annotated[StrictInt, Field(ge=0)]
Name = Annotated[StrictStr, StringConstraints(min_length=1, pattern=r"\S")]

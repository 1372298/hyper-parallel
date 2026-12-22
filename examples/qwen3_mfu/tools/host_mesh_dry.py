# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Keep the real rank map out of fake-tensor dispatch for this dry-run only."""
import os
from typing import Any

if int(os.environ["RANK"]) != 0:
    raise SystemExit(0)

from torch._subclasses.fake_tensor import unset_fake_temporarily
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.tools.dryrun.__main__ import main

unflatten = DeviceMesh._unflatten


def host_unflatten(mesh: DeviceMesh, *args: Any, **kwargs: Any) -> Any:
    """Keep rank mapping on the host while simulating all other tensors."""
    with unset_fake_temporarily():
        return unflatten(mesh, *args, **kwargs)


DeviceMesh._unflatten = host_unflatten
main()

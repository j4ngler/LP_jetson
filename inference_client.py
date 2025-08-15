import tensorrt as trt

engine_path = "model/LP_ocr_nano_62.engine"
TRT_LOGGER = trt.Logger(trt.Logger.INFO)

with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as rt:
    engine = rt.deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()

    # Nếu input dynamic, set shape giả định
    for i in range(engine.num_bindings):
        if engine.binding_is_input(i):
            shp = engine.get_binding_shape(i)
            if -1 in shp:
                ctx.set_binding_shape(i, (1, 3, 640, 640))

    print(f"num_bindings = {engine.num_bindings}")
    for i in range(engine.num_bindings):
        name = engine.get_binding_name(i)
        is_in = engine.binding_is_input(i)
        shp = tuple(ctx.get_binding_shape(i))
        dtype = engine.get_binding_dtype(i)
        print(f"{i}: {name} {'IN' if is_in else 'OUT'} shape={shp} dtype={dtype}")
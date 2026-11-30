import torch
import multiprocessing as mp
import psutil



def graph_size(size: int, K: int, d: int) -> int:
    """
    Return the number of elements in dense graph representation A, X and F given graph size and features dimensions.

    Parameters
    ----------
    size : int
        Number of nodes.
    K : int
        Number of node features.
    d : int
        Number of edge features.

    Returns
    -------
    int
        size*K + size**2*(1+d) elements. Multiply by the dtype's element
        size to obtain bytes when all components share the same dtype.
    """
    return size * K + size * size * (1 + d)


def cpu_storage(tensors, seen=None):
    """
    Count CPU tensor storage avoiding double-counting tensors that share the same storage. The function excludes GPU tensors
    and non-tensor objects.

    Parameters
    ----------
    tensors : iterable of torch.Tensor
        Tensors to be counted.
    seen : set, optional
        Set of already visited storage locations. If None, a new set is created.
    
    Returns
    -------
    int
        Total memory occupied by the tensors in bytes, excluding GPU tensors and non-tensor objects.
    """
    seen = set() if seen is None else seen # Set of already visited storage locations
    total = 0 # Total memory occupied by the tensors in bytes

    # Loop over all tensors
    for tensor in tensors:

        # Exclude non-CPU tensors and non-tensor objects
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu": # Exclude non-CPU tensors
            continue

        # Check if the tensor has a different layout from the usual one (torch.strided)
        """
        The following block apply a correct memory estimation for torch tensors with a non-standard layout. In particular, the
        following steps are performed:
            - Define "parts" -> Tuple which contains all the components of the tensor that occupy memory (for both 
            torch.sparse_coo and torch.sparse_csr layouts) and that are represented as standard torch.Tensor objects.
            - Compute "total" -> Calculate the memory occupied by these components using a recursive call of the function.
        """
        if tensor.layout != torch.strided:
            if tensor.layout == torch.sparse_coo:
                parts = (tensor._indices(), tensor._values())
            elif tensor.layout == torch.sparse_csr:
                parts = (tensor.crow_indices(), tensor.col_indices(), tensor.values())
            else:
                raise ValueError("Memory estimation supports dense, COO and CSR tensors")
            total += cpu_storage(parts, seen)
            continue

        # Correct case: tensor is a CPU tensor with standard layout
        storage = tensor.untyped_storage() # Extract the object pointing to the underlying memory block associated to the tensor (tensor sharing same storage will give back the same storage object)
        
        # Tensor storage identifier
        """
        - key -> Tuple of values for each tensor storage containing its adress and memory occupied in bytes.
        - storage.data_ptr() -> Returns the address of the first element of the storage in memory (pointer to a location).
        - storage.nbytes() -> Returns the number of bytes occupied by the storage.
        """
        key = (storage.data_ptr(), storage.nbytes())

        # Update total storage in bytes only if the storage location is new
        if key not in seen: # Check if the current memory cell has already been counted
            seen.add(key) # Add the new storage location to the list ov visited storages
            total += storage.nbytes() # Update the total occupied memory
    return total



def gpu_storage(tensors, seen=None, device: torch.device | str = "cuda"):
    """
    Count storage on the selected CUDA device, avoiding duplicate shared storage. Excludes CPU tensors
    and non-tensor objects.

    Parameters
    ----------
    tensors : iterable of torch.Tensor
        Tensors to be counted.
    device : torch.device or str, default = "cuda"
        CUDA device to count, e.g. cuda:0. Other device types match no tensors
        and return zero.
    seen : set, optional
        Set of already visited storage locations. If None, a new set is created.
    
    Returns
    -------
    int
        Total memory occupied by the tensors in bytes, excluding CPU tensors and non-tensor objects.
    """
    device = torch.device(device)
    # Bare cuda refers to the current device when CUDA is available.
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)
    seen = set() if seen is None else seen # Set of already visited storage locations
    total = 0 # Total memory occupied by the tensors in bytes

    # Loop over all tensors
    for tensor in tensors:

        # Exclude non-CUDA tensors and non-tensor objects
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda": # Exclude non-CUDA tensors
            continue

        # Exclude tensors on a different CUDA device
        if tensor.device != device:
            continue

        # Check if the tensor has a different layout from the usual one (torch.strided)
        """
        The following block apply a correct memory estimation for torch tensors with a non-standard layout. In particular, the
        following steps are performed:
            - Define "parts" -> Tuple which contains all the components of the tensor that occupy memory (for both 
            torch.sparse_coo and torch.sparse_csr layouts) and that are represented as standard torch.Tensor objects.
            - Compute "total" -> Calculate the memory occupied by these components using a recursive call of the function.
        """
        if tensor.layout != torch.strided:
            if tensor.layout == torch.sparse_coo:
                parts = (tensor._indices(), tensor._values())
            elif tensor.layout == torch.sparse_csr:
                parts = (tensor.crow_indices(), tensor.col_indices(), tensor.values())
            else:
                raise ValueError("Memory estimation supports dense, COO and CSR tensors")
            total += gpu_storage(parts, seen, device=device)
            continue

        # Correct case: tensor is a CUDA tensor with standard layout
        storage = tensor.untyped_storage() # Extract the object pointing to the underlying memory block associated to the tensor (tensor sharing same storage will give back the same storage object)
        
        # Tensor storage identifier
        """
        - key -> Tuple of values for each tensor storage containing its adress and memory occupied in bytes.
        - storage.data_ptr() -> Returns the address of the first element of the storage in memory (pointer to a location).
        - storage.nbytes() -> Returns the number of bytes occupied by the storage.
        """
        key = (tensor.device, storage.data_ptr(), storage.nbytes())

        # Update total storage in bytes only if the storage location is new
        if key not in seen: # Check if the current memory cell has already been counted
            seen.add(key) # Add the new storage location to the list ov visited storages
            total += storage.nbytes() # Update the total occupied memory
    return total


def gradients_storage(parameters) -> int:
    """
    Return expected gradient storage in bytes for trainable parameters. Total occupied storage is computed by looping
    over all trainable parameters in the model and counting memory required as: 
    
    (number_of_elements_to_store) x (single_storage_size)

    Parameters
    ----------
    parameters : iterable of torch.Tensor
        Model parameters. Only tensors with requires_grad=True are counted.

    Returns
    -------
    int
        Expected bytes assuming one gradient with the same shape and dtype
        as each trainable parameter.
    """
    return sum(p.numel() * p.element_size() for p in parameters if p.requires_grad)



def optimizer_storage(optimizer: torch.optim.Optimizer,
                      device: torch.device | str = "cpu") -> int:
    """
    Compute optimizer state bytes on the selected device after initialization. For every trainable parameter, the optimizer
    may allocate memory estimated as: 
    
    (number_of_elements_to_store) x (single_storage_size) x (optimizer_factor)

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer attached to model.
    device : str or torch.device, default = "cpu"
        Selected training device to estimate memory requirements:
            - device : "cpu" -> Evaluates memory requirements considering all CPU-resident tensors.
            - device : "cuda" -> Evaluates memory requirements only for typical instances always allocated on CPU.

    Returns
    -------
    int
        Expected bytes assuming one optimizer state with the same shape and dtype as each trainable parameter.
    """
    # An unspecified index includes all devices of that type; cuda:0 selects one.
    device = torch.device(device)

    total = 0 # Initialize total storage

    # Loop over all parameter groups (determine additional storage required by the specific optimizer)
    for group in optimizer.param_groups:
        # Count only parameters on the selected device
        size = sum(p.numel() * p.element_size() for p in group["params"] if p.device.type == device.type
                   and (device.index is None or p.device.index == device.index))
        if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
            factor = 2 + int(group.get("amsgrad", False))
        elif isinstance(optimizer, torch.optim.RMSprop):
            factor = 1 + int(group.get("momentum", 0) > 0) + int(group.get("centered", False))
        elif isinstance(optimizer, torch.optim.Adagrad):
            factor = 1
        elif isinstance(optimizer, torch.optim.SGD):
            factor = int(group.get("momentum", 0) > 0)
        else:
            raise ValueError("Unsupported optimizer for memory estimation")
        
        total += factor * size # Count full-sized accumulators for parameters on the selected device

        # Additional counter storage required by some optimzers
        if not isinstance(optimizer, torch.optim.SGD):
            for parameter in group["params"]:
                step = optimizer.state.get(parameter, {}).get("step")
                if isinstance(step, torch.Tensor):
                    if (step.device.type == device.type and # Device check
                            (device.index is None or step.device.index == device.index)):
                        total += step.numel() * step.element_size()
    return total



def measure_rss_storage(function, config, sampling_interval=0.001):
    """
    Measure the observed Resident Set Size (RSS) peak of a function in a fresh new process. Memory values expressed in bytes.
    Main steps performed by the function are:

    - Step 1 : start a new process and allow for simultaneous execution and communication between:
        - parent sub-process: responsible for measuring memory usage and controlling the child process.
        - child sub-process: responsible for executing the function to be measured and sending back results. 

    - Step 2 : initialize child process and extract baseline RSS, which is not included on the peak measurement we want
    to estimate from the target function.

    - Step 3 : measure progressive memory usage from the main body of the target function. measurements are performed with a
    time lag equal to sampling_interval between consecutive measurements.

    - Step 4 : final measurement and child process closure.

    Parameters
    ----------
    function : callable
        Module-level, spawn-compatible function accepting (connection, config) as input parameters.
        To properly communicate with parent process, the function should be structured as follows:
            - initialization : after setting up the model and inputs, it must send {"status": "ready"} 
            to the parent process and wait for "start" via recv() before executing the measured code.
            - main execution : after initialization, it should execute the target code and send a 
            dictionary with status="done" and any experiment-specific results.
            - closure : after sending the results, it should wait for "release" message from the parent process
            while keeping its outputs alive and finally close its connection.
    config : object
        Spawn-compatible configuration dictionary passed unchanged to the function.
    sampling_interval : float, default = 0.001
        Maximum wait between RSS samples, in seconds. Short peaks can be missed.

    Returns
    -------
    dict
        - baseline_bytes: RSS after initialization and before the start signal.
        - peak_bytes: largest observed RSS, including the final measurement.
        - result: final dictionary sent by the child, without interpretation.
    """
    #-----------------------------------------------------------------------------
    # Step 1 : setup parent and child sub-processes
    #-----------------------------------------------------------------------------
    """
    Python allows to create multiple processes that can run simultaneously and communicate with each other. Here the goal
    is to build two simultaneous sub-processes for memory measurement and code exectuion, estabilishing a communication channel
    between them which is made of two endpoints (parent and child). Then each sub-process is associated to one single
    communication endpoint.
    """
    context = mp.get_context("spawn") # Python object able to generate processes and connections between processes, ignoring storage coming from previous processes ("spawn" option)
    parent, child = context.Pipe() # Build a communication channel to exchange information
    worker = context.Process(target=function, args=(child, config)) # Create the child process to run the target function code
    worker.start() # Let the new process begin
    child.close() # Close the child endpoint for the current process -> from this moment on, the current process is the parent and the "worker" one is the child
    try:
        #-----------------------------------------------------------------------------
        # Step 2: child process initialization and baseline RSS measurement
        #-----------------------------------------------------------------------------
        ready = parent.recv() # Pauses the current process until an object is received from the child process by the instruction .send()
        if ready["status"] == "error": # Interrupt the code if the received communication contains an error message
            raise RuntimeError(ready["message"])

        process = psutil.Process(worker.pid) # Create a new object that allows to monitor memory usage of the child process, using its PID (process ID)
        baseline = process.memory_info().rss # Compute baseline RSS after initialization only
        peak = baseline # Initialize the peak memory usage to the baseline value

        #-----------------------------------------------------------------------------
        # Step 3: measure progressive memory usage of the target function
        #-----------------------------------------------------------------------------
        """
        .poll() method pauses the execution of the parent process until a communication is received or until maximum waiting time
        is reached. Then:
            - if a communication is received : store communication and exits the while loop.
            - if no communication is received : goes back to the beginning of the while loop and keep measuring memory usage.
        """
        parent.send("start") # Allow the child process to proceed
        while True: # Loop until the child process sends a communication (either success or failure)
            peak = max(peak, process.memory_info().rss) # Measure progressive demand in the child process
            if parent.poll(sampling_interval): # Check for a communication from the child, waiting for a maximum of sampling_interval seconds
                result = parent.recv() # Store the received communication
                break # Exit while loop
        if result["status"] == "error": # Evaluate run outcome
            raise RuntimeError(result["message"])
        
        # -----------------------------------------------------------------------------
        # Step 4: final measurement and process closure
        # -----------------------------------------------------------------------------
        """
        finally statement acts toghether with try/except instruction and basically executes the code inside the
        statement regardless of the success or failure of the code inside the try statement.
        """
        peak = max(peak, process.memory_info().rss) # Final peak measurement after child process completion
        parent.send("release") # Release last communication to child process
        worker.join() # Wait for the child process to finish
    finally:
        if worker.is_alive(): # Check whether child process is still running
            worker.terminate() # Terminate child process
            worker.join() # Waiting child process termination
        parent.close() # Close parent endpoint of the communication channel
        worker.close() # Close child process object (since the process associated to that endpoint is already terminated)

    return {"baseline_bytes": baseline, "peak_bytes": peak, "result": result}


def measure_gpu_storage(function, config):
    """
    Measure the observed GPU allocation peak of a function in a fresh new process. Memory values expressed in bytes.
    Main steps performed by the function are:

    - Step 1 : start a new process and allow for simultaneous execution and communication between:
        - parent sub-process: responsible for starting multiple independent runs of the child process and collecting results.
        - child sub-process: responsible for executing the function to be measured, measuring its GPU allocation and sending
        back results. 

    - Step 2 : initialize child process.

    - Step 3 : receive results from the child process.

    - Step 4 : child process closure.

    Parameters
    ----------
    function : callable
        Module-level, spawn-compatible function accepting (connection, config) as input parameters.
        To properly communicate with parent process, the function should be structured as follows:
            - initialization : after setting up the model and inputs, it must send {"status": "ready"} 
            to the parent process and wait for "start" via recv() before executing the measured code.
            - main execution : after initialization, it should execute the target code, measure its GPU allocation
            and send a dictionary with status="done" and any experiment-specific results.
            - closure : after sending the results, it should wait for "release" message from the parent process
            while keeping its outputs alive and finally close its connection.
    config : object
        Spawn-compatible configuration dictionary passed unchanged to the function.

    Returns
    -------
    dict
        final dictionary of memory measurements sent by the child process.
    """
    #-----------------------------------------------------------------------------
    # Step 1 : setup parent and child sub-processes
    #-----------------------------------------------------------------------------
    """
    Python allows to create multiple processes that can run simultaneously and communicate with each other. Here the goal
    is to build two simultaneous sub-processes for memory measurement and code exectuion, estabilishing a communication channel
    between them which is made of two endpoints (parent and child). Then each sub-process is associated to one single
    communication endpoint.
    """
    context = mp.get_context("spawn") # Python object able to generate processes and connections between processes, ignoring storage coming from previous processes ("spawn" option)
    parent, child = context.Pipe() # Build a communication channel to exchange information
    worker = context.Process(target=function, args=(child, config)) # Create the child process to run the target function code
    worker.start() # Let the new process begin
    child.close() # Close the child endpoint for the current process -> from this moment on, the current process is the parent and the "worker" one is the child
    try:
        #-----------------------------------------------------------------------------
        # Step 2: child process initialization
        #-----------------------------------------------------------------------------
        ready = parent.recv()  # Pauses the current process until an object is received from the child process by the instruction .send()
        if ready["status"] == "error": # Interrupt the code if the received communication contains an error message
            raise RuntimeError(ready["message"])
        parent.send("start") # Allow the child process to proceed

        #-----------------------------------------------------------------------------
        # Step 2: Store the received child measurement communication
        #-----------------------------------------------------------------------------
        result = parent.recv() # Storage measurements
        if result["status"] == "error": # Evaluate run outcome
            raise RuntimeError(result["message"]) # Wait for the child process to finish

        #-----------------------------------------------------------------------------
        # Step 4: process closure
        #-----------------------------------------------------------------------------
        parent.send("release") # Release last communication to child process
        worker.join() # Wait for the child process to finish
    finally:
        if worker.is_alive(): # Check whether child process is still running
            worker.terminate() # Terminate child process
            worker.join() # Waiting child process termination
        parent.close() # Close parent endpoint of the communication channel
        worker.close()# Close child process object (since the process associated to that endpoint is already terminated)

    return result

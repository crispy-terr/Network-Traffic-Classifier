This program downloads the entire CIC-IDS2017 dataset.

To run AI:
    1. in a virtual environment, download packages from requirements txt
    2. run main.py - this will preprocess the dataset and enter the main loop
    3. Train model
    4. Test (optional)
    5. Classify file with csv generated with pcap_to_flows.py

To run pcap_to_flows:
    1. In a separate virtual environment using python3.12, download packages from pcap_req.txt
    2. Run pcap_to_flows.py and provide it the location of a pcap file

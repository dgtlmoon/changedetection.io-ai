from setuptools import find_packages, setup

setup(
    name='changedetection.io-price-finder-ml',
    version='0.0.1',
    description='Finds the price on product pages that have no product data, for changedetection.io: a small machine learning '
                'model that looks at the page the way a person does, in a millisecond',
    long_description=open('README.md', encoding='utf-8').read(),
    long_description_content_type='text/markdown',
    author='Leigh Morresi and the changedetection.io contributors',
    url='https://changedetection.io/plugins',
    project_urls={
        'Source': 'https://github.com/dgtlmoon/changedetection.io-price-finder-ML',
        'Issues': 'https://github.com/dgtlmoon/changedetection.io-price-finder-ML/issues',
        'changedetection.io': 'https://changedetection.io',
    },
    license='Apache-2.0',
    packages=find_packages(include=['changedetectionio_price_finder_ml*']),
    # changedetection.io itself is not listed, this is installed into it. requests and loguru come with it
    install_requires=[],
    entry_points={'changedetectionio': ['price_finder_ml = changedetectionio_price_finder_ml.plugin']},
    python_requires='>=3.11',
    keywords='changedetection, price monitoring, price tracking, restock alerts, product price, discount, machine learning, web scraping',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Environment :: Web Environment',
        'Intended Audience :: End Users/Desktop',
        'Topic :: Internet :: WWW/HTTP :: Site Management',
        'Programming Language :: Python :: 3',
    ],
)

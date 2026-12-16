# -*- coding: utf-8 -*-

import importlib.metadata


try:
    __version__ = importlib.metadata.__version__ = importlib.metadata.version(
        "colorado"
    )
except importlib.metadata.PackageNotFoundError:
    __version__ = None

version_list = __version__.split('.')
version_num = [int(x) for x in version_list[:3]]
version_major, version_minor, version_micro = version_num
version_extra = '' if len(version_list) < 4 else version_list[3]

CLASSIFIERS = [
    "Programming Language :: Python",
    "License :: OSI Approved :: GNU General Public License v2 (GPLv2)",
    "Operating System :: OS Independent"]


description = "A plotly interface for pyAims (brain images)"

# versions for dependencies
SPHINX_MIN_VERSION = '1.0'

# Main setup parameters
NAME = 'Colorado'
PROJECT = 'colorado'
ORGANISATION = "neurospin"
MAINTAINER = "nobody"
MAINTAINER_EMAIL = "support@neurospin.info"
DESCRIPTION = description
URL = "https://github.com/neurospin/colorado"
DOWNLOAD_URL = "https://github.com/neurospin/colorado"
LICENSE = "CeCILL-B"
AUTHOR = "Marco Pascucci"
AUTHOR_EMAIL = 'marpas.paris@gmail.com'
PLATFORMS = "OS Independent"
PROVIDES = ["colorado"]
REQUIRES = ['plotly', 'numpy']
EXTRA_REQUIRES = {
    "doc": ["sphinx>=" + SPHINX_MIN_VERSION]}

brainvisa_build_model = 'pure_python'
